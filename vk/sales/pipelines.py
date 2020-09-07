from vk.base.pipelines import BasePipeline


class Pipeline(BasePipeline):
    def _create_submission_df(self):
        preds = self.model_wrapper.predict(self.get_sub_ds())
        shops_to_train = self.data_loader.shops_to_train
        df_test = self.data_loader.df_test
        submission = df_test[df_test["shop_id"].isin(shops_to_train)]["ID"].to_frame()
        submission["item_cnt_month"] = preds
        return submission


class TuningPipeline(BasePipeline):
    def _create_submission_df(self):
        pass
