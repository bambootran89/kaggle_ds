from vk.base.pipelines import BasePipeline
from vk.utils.logger import logger


class Pipeline(BasePipeline):
    def _create_submission(self, name):
        logger.info("Creating submission file ...")
        preds = self.model_wrapper.predict(self.get_sub_ds())
        shops_to_train = self.data_loader.shops_to_train
        df_test = self.data_loader.df_test
        submission = df_test[df_test["shop_id"].isin(shops_to_train)]["ID"].to_frame()
        submission["item_cnt_month"] = preds
        submission_path = f"./submissions/{name}.csv"
        logger.info(f"Saving submission to {submission_path}")
        submission.to_csv(submission_path, index=False)
        logger.info(f"submission was saved to {submission_path}")


class TuningPipeline(BasePipeline):
    def _create_submission(self, name):
        pass
