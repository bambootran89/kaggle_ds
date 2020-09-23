import os

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from vk.base.pipelines import BasePipeline
from vk.utils.logger import logger


class Pipeline(BasePipeline):
    def _create_submission_df(self):
        logger.info("Predicting data...")
        preds = self.model_wrapper.predict(self.get_sub_ds())
        sample_submission = pd.read_csv(
            os.path.join(self.data_loader.data_dir, "sample_submission.csv")
        )
        sample_submission["is_attributed"] = preds
        return sample_submission

    def _analysis_error(self):
        feature, true_labels = self.data_loader.get_feature_and_label_val()
        preds = self.model_wrapper.predict_ds(feature)

        analysis_error_dir = self.exp_manager.create_analysis_error_dir()
        if not os.path.exists(analysis_error_dir):
            os.mkdir(analysis_error_dir)
        df = covert_to_dataframe(feature)
        df["true_labels"] = true_labels
        df["preds"] = preds
        # Save auc of each feature
        logger.info(f"Saving file auc score for each feature")
        for i in ["app", "device", "os", "channel"]:
            auc_df = auc_calculation_features(df, i).reset_index(drop=True)
            csv_file = os.path.join(os.path.join(analysis_error_dir, f"{i}_auc.csv"))
            auc_df.to_csv(csv_file, index=False)

        threshold, f1 = get_threshhold_f1(preds, true_labels)
        logger.info("Threshold: {}, f1_score: {}".format(threshold, f1))
        preds = (preds >= threshold) * 1
        cnf_matrix = confusion_matrix(true_labels, preds, normalize="true")
        logger.info("Confusion matrix:")
        logger.info(cnf_matrix)


def covert_to_dataframe(feature):
    """Covert Dataset to DataFrame"""
    if isinstance(feature, pd.DataFrame):
        return feature
    else:
        feature = next(iter(feature))
        df = pd.DataFrame.from_records(feature)
        for i in df.columns:
            df[i] = df[i].astype(int)
        return df


def auc_calculation_features(df: pd.DataFrame, feature: str) -> pd.DataFrame:
    """Calculate the auc for each feature in df"""
    feature_df = pd.DataFrame(columns=[feature, "auc", "num_of_elements"])
    for i in df[feature].unique():
        temp = df.loc[df[feature] == i]
        try:
            auc = roc_auc_score(temp["true_labels"].values, temp["preds"].values)
            feature_df = feature_df.append(
                pd.DataFrame(
                    {feature: [i], "auc": [auc], "num_of_elements": [len(temp)]}
                )
            )
        except Exception as ex:
            logger.info(ex)
            pass

    auc_df = feature_df.sort_values(by="auc", ascending=True)
    return auc_df


def get_threshhold_f1(preds, true_labels):
    threshold = 0
    f1 = 0
    for i in range(0, 1000):
        threshold_i = i / 1000
        preds_i = (preds >= threshold_i) * 1
        f1_score_i = f1_score(true_labels, preds_i)
        if f1_score_i > f1:
            f1 = f1_score_i
            threshold = threshold_i
    return threshold, f1
