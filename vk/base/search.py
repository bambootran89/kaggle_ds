from abc import ABC, abstractmethod

import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from skopt import BayesSearchCV

from vk.utils.utils import save_as_pickle


class BaseSearch(ABC):
    def __init__(self, estimator, tuning_params, cv, tuning_config, fit_params):
        self.estimator = estimator
        self.tuning_params = tuning_params
        self.cv = cv
        self.tuning_config = tuning_config
        self.fit_params = fit_params
        self.search_params = None
        self.search = None

    @abstractmethod
    def fit(self, feature, label):
        pass

    def create_report(self) -> None:
        model = self.search.best_estimator_
        best_idx = self.search.best_index_

        # create report
        cv_results = pd.DataFrame(self.search.cv_results_)
        cv_mean = abs(cv_results.loc[best_idx, "mean_test_score"])
        cv_std = cv_results.loc[best_idx, "std_test_score"]
        print("----------------------")
        print(model)
        print("----------------------")
        print("best params: ", self.search.best_params_)
        print("----------------------")
        print("cross_val: mean=", cv_mean, ", std=", cv_std)

    def save_model(self, model_dir: str, phase: str):
        save_as_pickle(self.search.best_estimator_, model_dir, phase)


class GridSearch(BaseSearch):
    def __init__(self, estimator, tuning_params, cv, tuning_config, fit_params):
        super(GridSearch, self).__init__(
            estimator, tuning_params, cv, tuning_config, fit_params
        )
        self.search_params = self.tuning_config.search.grid_params
        self.search = GridSearchCV(
            self.estimator,
            self.tuning_params,
            cv=self.cv,
            scoring=self.tuning_config.score,
            **self.search_params
        )

    def fit(self, feature, label):
        self.search.fit(feature, label, **self.fit_params)


class RandomSearch(BaseSearch):
    def __init__(self, estimator, tuning_params, cv, tuning_config, fit_params):
        super(RandomSearch, self).__init__(
            estimator, tuning_params, cv, tuning_config, fit_params
        )
        self.search_params = self.tuning_config.search.random_params
        self.search = RandomizedSearchCV(
            self.estimator,
            self.tuning_params,
            cv=cv,
            scoring=self.tuning_config.score,
            **self.search_params
        )

    def fit(self, feature, label):
        self.search.fit(feature, label, **self.fit_params)


class BayesSearch(BaseSearch):
    def __init__(self, estimator, tuning_params, cv, tuning_config, fit_params):
        super(BayesSearch, self).__init__(
            estimator, tuning_params, cv, tuning_config, fit_params
        )
        self.search_params = self.tuning_config.search.bayes_params
        self.tuning_params = {k: tuple(v) for k, v in self.tuning_params.items()}
        self.search = BayesSearchCV(
            self.estimator,
            self.tuning_params,
            cv=self.cv,
            fit_params=self.fit_params,
            scoring=self.tuning_config.score,
            **self.search_params
        )

    def fit(self, feature, label):
        self.search.fit(feature, label)
