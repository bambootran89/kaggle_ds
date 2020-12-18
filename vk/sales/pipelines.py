import os

import numpy as np
import pandas as pd
from loguru import logger

from vk.base.pipelines import BasePipeline, BaseStackingPipeline


class Pipeline(BasePipeline):
    def _create_submission_df(self):
        preds = self.model_wrapper.predict(self.get_sub_ds())
        shops_to_train = self.data_loader.shops_to_train
        df_test = self.data_loader.df_test
        submission = df_test[df_test["shop_id"].isin(shops_to_train)]["ID"].to_frame()
        submission["item_cnt_month"] = preds
        return submission

    # TODO: remove this method in favor of analyze model.
    def _analysis_error(self):
        feature, true_labels = self.data_loader.get_feature_and_label_val()
        preds = self.model_wrapper.predict(feature)
        analysis_error_dir = self.exp_manager.create_analysis_error_dir()
        if not os.path.exists(analysis_error_dir):
            os.mkdir(analysis_error_dir)
        df = feature
        df["true_labels"] = true_labels
        df["preds"] = preds

        df["se"] = np.square(df["preds"] - df["true_labels"])
        mse = df.groupby(["shop_id", "item_id"])["se"].mean()
        rmse = np.sqrt(mse).sort_values(ascending=False)
        logger.info(rmse.head(20))
        rmse.to_csv(os.path.join(analysis_error_dir, "shop_item_rmse.csv"))

        # Save rmse of shop and item individually
        list_group = ["shop", "item"]
        for i in list_group:
            mse = df.groupby(f"{i}_id").mean()["se"]
            rmse = np.sqrt(mse).sort_values(ascending=False)
            logger.info(rmse.head(20))
            rmse.to_csv(os.path.join(analysis_error_dir, f"{i}_rmse.csv"))
            logger.info("Saving in file: {}_rmse.csv", i)


class StackingPipeline(BaseStackingPipeline):
    def _create_submission_df(self):
        meta_sub_features = pd.DataFrame(self._get_meta_features(self.get_sub_ds()))
        preds = self.model_wrapper.predict(meta_sub_features)
        submission = self.data_loader.df_test["ID"].to_frame()
        submission["item_cnt_month"] = preds
        return submission

    def _analysis_error(self):
        pass
