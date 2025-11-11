import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, classification_report
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
import joblib
import shap
import matplotlib.pyplot as plt

# Define feature names
NUMERIC_FEATURES = ['INCOME', 'LOAN_AMOUNT', 'CREDIT_SCORE', 'AGE', 'EMPLOYMENT_YEARS']
CATEGORICAL_FEATURES = ['HOME_OWNERSHIP', 'LOAN_PURPOSE', 'HAS_PREVIOUS_DEFAULT']
TARGET_COLUMN = 'IS_DEFAULT'


def create_synthetic_data(n_samples=20000):
    """Creates a synthetic dataset for credit risk assessment."""
    print(f"Generating {n_samples} synthetic data samples...")
    np.random.seed(42)

    data = {}
    # Generate numeric features
    data['INCOME'] = np.random.lognormal(mean=11, sigma=0.5, size=n_samples)
    data['LOAN_AMOUNT'] = np.random.lognormal(mean=9.5, sigma=0.8, size=n_samples)
    data['CREDIT_SCORE'] = np.random.randint(300, 850, size=n_samples)
    data['AGE'] = np.random.randint(18, 70, size=n_samples)
    data['EMPLOYMENT_YEARS'] = np.random.randint(0, 40, size=n_samples)

    # Generate categorical features
    data['HOME_OWNERSHIP'] = np.random.choice(['RENT', 'MORTGAGE', 'OWN'], size=n_samples, p=[0.45, 0.45, 0.1])
    data['LOAN_PURPOSE'] = np.random.choice(['DEBT_CONSOLIDATION', 'CREDIT_CARD', 'HOME_IMPROVEMENT', 'OTHER'], 
                                            size=n_samples, p=[0.5, 0.2, 0.15, 0.15])
    data['HAS_PREVIOUS_DEFAULT'] = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])

    # Create the target variable correlated with features
    scores = (
        -data['INCOME'] / 50000 +
        data['LOAN_AMOUNT'] / 20000 -
        data['CREDIT_SCORE'] / 100 +
        (data['HOME_OWNERSHIP'] == 'RENT').astype(int) * 1.5 +
        (data['LOAN_PURPOSE'] == 'DEBT_CONSOLIDATION').astype(int) * 0.5 +
        data['HAS_PREVIOUS_DEFAULT'] * 3 +
        np.random.normal(0, 2, n_samples)
    )

    # Imbalanced target (10% defaults)
    threshold = np.percentile(scores, 90)
    data[TARGET_COLUMN] = (scores > threshold).astype(int)

    df = pd.DataFrame(data)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype('category')

    print(f"Data generation complete. Class distribution:\n{df[TARGET_COLUMN].value_counts(normalize=True)}")
    return df


def build_pipeline():
    """Builds the preprocessing + SMOTE + LightGBM pipeline."""
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERIC_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES)
        ],
        remainder='passthrough'
    )

    pipeline = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=42)),
        ('model', LGBMClassifier(random_state=42, n_jobs=-1))
    ])

    return pipeline


def main():
    """Main function for training, evaluation, and SHAP analysis."""
    # 1. Generate data
    data = create_synthetic_data(n_samples=20000)

    # 2. Split features & labels
    X = data.drop(TARGET_COLUMN, axis=1)
    y = data[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Train pipeline
    print("\nTraining model pipeline...")
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print("✅ Training complete.")

    # 4. Evaluate model
    print("\nEvaluating model performance...")
    y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
    auc_score = roc_auc_score(y_test, y_pred_proba)
    print(f"Test Set AUC-ROC Score: {auc_score:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, pipeline.predict(X_test)))

    # 5. Save pipeline
    model_filename = 'credit_model.pkl'
    print(f"\nSaving pipeline to {model_filename}...")
    joblib.dump(pipeline, model_filename)
    print("✅ Pipeline saved successfully.")

    # 6. SHAP Explanation
    print("\nGenerating SHAP summary plot...")
    preprocessor = pipeline.named_steps['preprocessor']
    model = pipeline.named_steps['model']

    # Transform test data
    X_test_transformed = preprocessor.transform(X_test)

    # Handle both dense and sparse data safely
    if hasattr(X_test_transformed, "toarray"):
        X_test_transformed_dense = X_test_transformed.toarray()
    else:
        X_test_transformed_dense = np.array(X_test_transformed)

    # Get correct feature names
    ohe_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(CATEGORICAL_FEATURES)
    all_feature_names = NUMERIC_FEATURES + list(ohe_feature_names)

    X_test_transformed_df = pd.DataFrame(X_test_transformed_dense, columns=all_feature_names)

    # Initialize SHAP explainer
    explainer = shap.TreeExplainer(model)
    # Calculate SHAP values (handle both new and old API versions)
    shap_values = explainer.shap_values(X_test_transformed_df)

    # Handle both list (old) and ndarray (new) formats
    if isinstance(shap_values, list):
        # For binary classification → use positive class
        shap_matrix = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        shap_matrix = shap_values  # already a 2D array

    # Ensure it's a 2D matrix
    if len(shap_matrix.shape) == 1:
        shap_matrix = shap_matrix.reshape(-1, 1)

    # Plot the SHAP summary
    shap.summary_plot(shap_matrix, X_test_transformed_df, show=False)
    plt.title("SHAP Summary: Feature Impact on Default Risk")
    plt.tight_layout()
    plot_filename = 'shap_summary.png'
    plt.savefig(plot_filename)
    plt.close()
    print(f"✅ SHAP summary plot saved as '{plot_filename}'.")

    plt.title("SHAP Summary: Feature Impact on Default Risk")
    plt.tight_layout()

    plot_filename = 'shap_summary.png'
    plt.savefig(plot_filename)
    plt.close()
    print(f"✅ SHAP summary plot saved as '{plot_filename}'.")


if __name__ == "__main__":
    main()
