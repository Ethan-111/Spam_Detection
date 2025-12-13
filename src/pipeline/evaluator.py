class Evaluator:
    """
    Core evaluator for Spam Detection models.
    """
 
    import pandas as pd
    import numpy as np
    from sklearn.model_selection import StratifiedKFold, GridSearchCV
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

    import mlflow

    from utils.config import N_SPLITS, RANDOM_STATE, POS_LABEL
    from utils.logger import get_logger, LogLevel



    def __init__(self):
        """Initialize the evaluator."""
        pass
    
    def calculate_metrics(self, y_true, y_pred):
        """
        Args: 
            y_true: True target values 
            y_pred: Predicted values 
            
        Returns:
            Dictionary with calculated metrics
        """
        
        acc = accuracy_score(y_true, y_pred)
        # zero_division=0 prevents crashes if the model predicts no spams
        prec = precision_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)
        rec = recall_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)
        f1 = f1_score(y_true, y_pred, pos_label=POS_LABEL, zero_division=0)

        # Create metrics dictionary
        metrics = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1
        }
        
        return metrics


    def cross_validate_model(self, model, X, y):
        """
        Perform cross-validation using StratifiedKFold.
    
        Args:
            X: Feature matrix 
            y: Target variable
            
        Returns:
            Dictionary with cross-validation results
        """
        logger = get_logger()
        logger.info(f"Cross-validating {model.__class__.__name__}...", LogLevel.NORMAL)
        
        cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        cv_strategy = "StratifiedKFold"
        
        fold_results = []

        # Ensure y is accessible by index
        y_np = y.values if isinstance(y, pd.Series) else y
        
        # Perform cross-validation enumerating folds
        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y_np)):    
            # Split data
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y_np[train_idx], y_np[val_idx]
            
            fold_model = model.__class__(**model.get_params())
            fold_model.fit(X_train, y_train)
            
            # Predict
            y_pred = fold_model.predict(X_val)
            
            # Calculate metrics and append to fold_results
            metrics = self.calculate_metrics(y_val, y_pred)
            metrics['fold'] = fold_idx + 1
            fold_results.append(metrics)
            
            # Logging
            logger.info(f"  Fold {fold_idx + 1}: Acc={metrics['accuracy']:.3f}, Prec={metrics['precision']:.3f}, Rec={metrics['recall']:.3f}")

        cv_results = {}
        for metric in fold_results[0].keys():
            values = [fold[metric] for fold in fold_results]
            cv_results[f'{metric}_mean'] = np.mean(values)
            cv_results[f'{metric}_std'] = np.std(values)
        
        # MLflow logging
        if mlflow.active_run():     
            for metric, value in cv_results.items():
                mlflow.log_metric(f"cv_{metric}", value)
            
            # Add additional CV metadata
            mlflow.log_param("cv_folds", N_SPLITS)
            mlflow.log_param("cv_strategy", cv_strategy)
            
        # Logging summary
        if logger.level >= LogLevel.NORMAL:
            print(f"  Average: Accuracy={cv_results['accuracy_mean']:.3f}±{cv_results['accuracy_std']:.3f}")
            print(f"  Average: F1-Score={cv_results['f1_mean']:.3f}±{cv_results['f1_std']:.3f}")
        
        return cv_results

    def hyperparameter_optimization_cv(self, model, param_grid, X, y):
            """
            Perform hyperparameter optimization using GridSearchCV.
            
            Args:
                param_grid: Dictionary of hyperparameters to search
                X: Feature matrix
                y: Target variable
                
            Returns:
                Tuple of (best_model, best_params, best_score)
            """
            logger = get_logger()
            logger.info(f"Optimizing hyperparameters for {model.__class__.__name__}...", LogLevel.NORMAL)
            
            cv_strategy = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
                
            scoring = 'f1' 

            grid_search = GridSearchCV(
                estimator=model,
                param_grid=param_grid,
                scoring=scoring,
                cv=cv_strategy,
                verbose=1, 
                n_jobs=-1  
            )

            grid_search.fit(X, y)

            best_score = grid_search.best_score_ 
            best_params = grid_search.best_params_
            best_model = grid_search.best_estimator_
            
            logger.success(f"Best F1-Score: {best_score:.3f}")
            if logger.level >= LogLevel.NORMAL:
                print(f"  Best parameters: {best_params}")
            
            return best_model, best_params, best_score
