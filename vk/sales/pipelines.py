import pandas as pd

from vk.base.pipelines import BasePipeline, BaseStackingPipeline


class Pipeline(BasePipeline):
    def _create_submission_df(self):
        preds = self.model_wrapper.predict(self.get_sub_ds())
        shops_to_train = self.data_loader.shops_to_train
        df_test = self.data_loader.df_test
        submission = df_test[df_test["shop_id"].isin(shops_to_train)]["ID"].to_frame()
        submission["item_cnt_month"] = preds
        return submission


class StackingPipeline(BaseStackingPipeline):
    def _create_submission_df(self):
        meta_sub_features = pd.DataFrame(self._get_meta_features(self.get_sub_ds()))
        preds = self.model_wrapper.predict(meta_sub_features)
        submission = self.data_loader.df_test["ID"].to_frame()
        submission["item_cnt_month"] = preds
        return submission

    def _analysis_error(self):
        pass
