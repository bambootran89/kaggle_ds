import numpy as np
from sklearn import metrics


def rmse(y, y_pred) -> float:
    """
    root mean square error
    """
    return np.sqrt(metrics.mean_squared_error(y_true=y, y_pred=y_pred))


def log_loss(y, y_pred) -> float:
    return metrics.log_loss(y, y_pred)
