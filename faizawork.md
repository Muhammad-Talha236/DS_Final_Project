# Team Member Task Assignment — Phase 5
## Loan Prediction / Loan Default Prediction Project

### 1. Assigned Responsibility

You are responsible for completing **Phase 5: Model Evaluation, Threshold Optimization, and Explainability**.

Your work must build on the completed Phases 1–4. Do not unnecessarily modify or repeat previous phases.

### 2. Tasks to Complete

#### Task 1: Model Evaluation
- Load the trained models from the existing model registry.
- Evaluate the available models using the validation dataset.
- Compare model performance using:
  - ROC-AUC
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - Confusion Matrix
  - ROC Curve
  - Precision-Recall Curve
- Create a clear comparison table.
- Explain which model performs best and why.

#### Task 2: Threshold Optimization
- Evaluate different classification thresholds instead of relying only on the default 0.50 threshold.
- Compare how changing the threshold affects precision, recall, and F1-score.
- Select a suitable threshold based on the project's objectives.
- Clearly explain why that threshold was selected.
- Use the validation dataset for threshold selection.
- Do not use the test dataset to tune the threshold.

#### Task 3: Model Explainability
- Identify the most important features influencing predictions.
- For Logistic Regression, analyze feature coefficients.
- For Decision Tree and Random Forest, analyze feature importance.
- Use suitable visualizations to present important features.
- Explain the findings in simple language.

#### Task 4: Final Model Selection
- Compare the evaluated models.
- Recommend the final model based on appropriate evaluation metrics.
- Explain the advantages and limitations of the selected model.
- Document the selected threshold and the reason for choosing it.

### 3. Important Technical Requirements

- Reuse the existing preprocessing and trained model pipelines.
- Do not fit preprocessing on validation or test data.
- Avoid data leakage.
- Keep the validation and test datasets separate.
- Make the work reproducible.
- Do not overwrite existing Phase 1–4 files.
- Keep all new code and outputs organized.

### 4. Expected Deliverables

By the end of Phase 5, provide:

1. A completed Phase 5 notebook.
2. Model evaluation comparison table.
3. Confusion matrices and evaluation curves.
4. Threshold comparison results and selected threshold.
5. Feature importance visualizations.
6. Final model selection with justification.
7. A short written report explaining the results.

### 5. Suggested Folder Structure

```text
notebooks/
    05_model_evaluation.ipynb

reports/
    model_comparison.csv
    threshold_analysis.csv
    phase_5_report.md

outputs/
    confusion_matrices/
    evaluation_curves/
    feature_importance/
```

### 6. Final Instructions

- First inspect the existing project structure and Phase 1–4 outputs.
- Understand how the models are saved and loaded before starting.
- Do not assume filenames, column names, or model configurations; inspect the actual project files.
- Do not change completed work without discussing it first.
- Run the notebook from beginning to end and verify that it executes successfully.
- Make sure all results are based on actual model outputs, not manually entered values.

### 7. Definition of Done

Phase 5 will be considered complete when all assigned tasks are implemented, the notebook runs successfully, evaluation results are reproducible, and the report clearly justifies the final model and threshold selection.