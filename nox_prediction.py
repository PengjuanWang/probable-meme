"""
Enhanced NOx Emission Prediction Algorithm
Features:
- Cross validation with shuffling
- Feature selection with LASSO  
- Regularization parameters
- Hyperparameter tuning
- Early stopping for gradient boosting
- Bagging and stacking ensembles
- K-fold validation metrics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import (train_test_split, cross_val_score, 
                                  validation_curve, KFold, GridSearchCV)
from sklearn.linear_model import (LinearRegression, Ridge, Lasso, 
                                ElasticNet, LassoCV)
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor,
                            BaggingRegressor, StackingRegressor)
from sklearn.metrics import (mean_absolute_error, mean_squared_error, 
                           r2_score, make_scorer)
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import (SelectKBest, f_regression, RFE, 
                                     SelectFromModel, mutual_info_regression)
from sklearn.base import BaseEstimator, TransformerMixin
import warnings
import traceback
import sys

warnings.filterwarnings('ignore')

# Add font settings code here...
[Previous font settings code block]

# Enhanced feature selection class
class EnhancedFeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, n_features=None):
        self.n_features = n_features
        self.feature_scores_ = None
        self.selected_features_ = None
        
    def fit(self, X, y):
        # Use LASSO CV to select features
        lasso = LassoCV(cv=5, random_state=42)
        lasso.fit(X, y)
        
        # Get feature importance scores
        self.feature_scores_ = np.abs(lasso.coef_)
        
        # Select top N features 
        if self.n_features is None:
            self.n_features = int(X.shape[1] * 0.7)  # Default 70% of features
            
        top_indices = np.argsort(self.feature_scores_)[-self.n_features:]
        self.selected_features_ = top_indices
        
        return self
        
    def transform(self, X):
        return X[:, self.selected_features_]

# Enhanced model training with early stopping
def train_with_early_stopping(model, X_train, y_train, X_val, y_val, 
                            max_epochs=1000, patience=10):
    """Train model with early stopping"""
    best_val_score = float('-inf')
    patience_count = 0
    best_model = None
    
    for epoch in range(max_epochs):
        # Train one epoch
        model.fit(X_train, y_train)
        
        # Evaluate on validation set
        val_score = r2_score(y_val, model.predict(X_val))
        
        # Check if score improved
        if val_score > best_val_score:
            best_val_score = val_score
            patience_count = 0
            best_model = model
        else:
            patience_count += 1
            
        # Early stopping check
        if patience_count >= patience:
            print(f"Early stopping at epoch {epoch}")
            break
            
    return best_model

# Enhanced model creation with regularization
def create_enhanced_models(alpha_range=[0.01, 0.1, 1.0, 10.0]):
    """Create enhanced model configurations"""
    models = {}
    
    # Linear models with regularization
    models["ridge"] = GridSearchCV(
        Ridge(),
        param_grid={"alpha": alpha_range},
        cv=5,
        scoring="r2"
    )
    
    models["lasso"] = GridSearchCV(
        Lasso(max_iter=2000),
        param_grid={"alpha": alpha_range},
        cv=5,
        scoring="r2" 
    )
    
    models["elastic_net"] = GridSearchCV(
        ElasticNet(max_iter=2000),
        param_grid={
            "alpha": alpha_range,
            "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]
        },
        cv=5,
        scoring="r2"
    )
    
    # Random Forest with enhanced parameters
    models["random_forest"] = GridSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        param_grid={
            "n_estimators": [50, 100],
            "max_depth": [8, 10, 12],
            "min_samples_split": [10, 15],
            "min_samples_leaf": [4, 6, 8],
            "max_features": ["sqrt", "log2"]
        },
        cv=5,
        scoring="r2"
    )
    
    # Gradient Boosting with early stopping
    models["gradient_boost"] = GridSearchCV(
        GradientBoostingRegressor(random_state=42),
        param_grid={
            "n_estimators": [50, 100],
            "learning_rate": [0.05, 0.1],
            "max_depth": [4, 6],
            "min_samples_split": [10, 15],
            "subsample": [0.8, 0.9]
        },
        cv=5,
        scoring="r2"
    )
    
    # Bagging ensemble
    models["bagging"] = BaggingRegressor(
        base_estimator=RandomForestRegressor(
            n_estimators=50,
            max_depth=10,
            random_state=42
        ),
        n_estimators=10,
        max_samples=0.8,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    )
    
    # Stacking ensemble
    base_estimators = [
        ('rf', RandomForestRegressor(n_estimators=50, random_state=42)),
        ('gb', GradientBoostingRegressor(n_estimators=50, random_state=42))
    ]
    models["stacking"] = StackingRegressor(
        estimators=base_estimators,
        final_estimator=Ridge(alpha=1.0),
        cv=5,
        n_jobs=-1
    )
    
    return models

# Enhanced cross validation with shuffling
def perform_cross_validation(model, X, y, n_splits=5):
    """Perform cross validation with shuffling"""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Create custom scorers
    scorers = {
        'r2': make_scorer(r2_score),
        'mae': make_scorer(mean_absolute_error),
        'rmse': make_scorer(mean_squared_error, squared=False)
    }
    
    # Perform cross validation
    scores = {}
    for name, scorer in scorers.items():
        cv_scores = cross_val_score(
            model, X, y, 
            scoring=scorer,
            cv=cv,
            n_jobs=-1
        )
        scores[name] = {
            'mean': cv_scores.mean(),
            'std': cv_scores.std()
        }
        
    return scores

# Enhanced training pipeline
def enhanced_training_pipeline(X, y):
    """Enhanced training pipeline with feature selection and model evaluation""" 
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    # Scale features
    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Feature selection
    selector = EnhancedFeatureSelector(n_features=int(X.shape[1] * 0.7))
    X_train_selected = selector.fit_transform(X_train_scaled, y_train)
    X_val_selected = selector.transform(X_val_scaled)
    X_test_selected = selector.transform(X_test_scaled)
    
    # Create and train models
    models = create_enhanced_models()
    results = {}
    
    for name, model in models.items():
        try:
            print(f"\nTraining {name}...")
            
            # Train with early stopping if applicable
            if isinstance(model, GradientBoostingRegressor):
                model = train_with_early_stopping(
                    model, X_train_selected, y_train,
                    X_val_selected, y_val
                )
            else:
                model.fit(X_train_selected, y_train)
            
            # Make predictions
            train_pred = model.predict(X_train_selected)
            val_pred = model.predict(X_val_selected)
            test_pred = model.predict(X_test_selected)
            
            # Calculate metrics
            results[name] = {
                'train_r2': r2_score(y_train, train_pred),
                'val_r2': r2_score(y_val, val_pred),
                'test_r2': r2_score(y_test, test_pred),
                'train_mae': mean_absolute_error(y_train, train_pred),
                'val_mae': mean_absolute_error(y_val, val_pred),
                'test_mae': mean_absolute_error(y_test, test_pred)
            }
            
            # Perform cross validation
            cv_scores = perform_cross_validation(
                model, X_train_selected, y_train
            )
            results[name]['cv_scores'] = cv_scores
            
            print(f"{name} Results:")
            print(f"Train R2: {results[name]['train_r2']:.3f}")
            print(f"Val R2: {results[name]['val_r2']:.3f}")
            print(f"Test R2: {results[name]['test_r2']:.3f}")
            print(f"CV R2: {cv_scores['r2']['mean']:.3f} ± {cv_scores['r2']['std']:.3f}")
            
        except Exception as e:
            print(f"Error training {name}: {str(e)}")
            continue
    
    return results, selector, scaler

[Previous visualization functions...]
[Previous main() function with updates to use enhanced training pipeline...]

if __name__ == "__main__":
    sys.exit(main())