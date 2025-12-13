class Evaluator:
    """
    Core evaluator for Spam Detection models.
    """
    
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
        prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

        # Create metrics dictionary
        metrics = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1': f1
        }
        
        return metrics
