import os

import numpy as np
import pandas as pd

from vk.sales.pipelines import Pipeline


def error_analysis(config_file, exp_name, file_name):
    pipeline = Pipeline(config_file)
    model_name = pipeline.model_wrapper.name
    rmse_dir = f"./error_analysis/{model_name}"
    if not os.path.exists(rmse_dir):
        os.mkdir(rmse_dir)
    feature, true_labels, pred_labels = pipeline.feature_val_ds(exp_name, file_name)
    feature["true_labels"] = true_labels
    feature["pred_labels"] = pred_labels
    df = pd.DataFrame()
    df["shop_id"] = feature["shop_id"]
    df["item_id"] = feature["item_id"]
    df["true_labels"] = true_labels
    df["pred_labels"] = pred_labels
    # Save rmse of shop_item
    df["rmse"] = np.abs(df["true_labels"] - df["pred_labels"])
    rmse = df.sort_values(by="rmse", ascending=False)
    csv_file = os.path.join(rmse_dir, "shop_item_rmse.csv")
    rmse.to_csv(csv_file, index=False)

    # Save rmse of shop and item individually
    list_group = ["shop", "item"]
    df["rmse"] = np.square(df["pred_labels"] - df["true_labels"])
    for i in list_group:
        mse = df.groupby(f"{i}_id").mean()["rmse"]
        rmse = np.sqrt(mse).sort_values(ascending=False)
        rmse.to_csv(f"{rmse_dir}/{i}_rmse.csv")
