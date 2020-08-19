import numpy as np
from sklearn.metrics import mean_squared_error


def rmse(y, y_pred) -> float:
    """
    root mean square error
    """
    return np.sqrt(mean_squared_error(y_true=y, y_pred=y_pred))
