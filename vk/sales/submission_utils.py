import typing

import pandas as pd

from vk.utils.logger import logger


def postprocess_submission(submission_path: str, threshold_months: int = 0):
    logger.info("Post Processing ...")
    assert submission_path.endswith(".csv"), submission_path
    shops_to_erase = _get_stop_shops(threshold_months)
    new_df = erase_stop_shops(submission_path, shops_to_erase)
    new_df = fix_fallout4(new_df)
    new_df = fix_digital(new_df)
    new_df = fix_items(new_df)
    new_submission_path = submission_path.replace(".csv", "_post.csv")
    new_df.to_csv(new_submission_path, index=False)
    logger.info(f"post submission was saved to {new_submission_path}")


def _get_stop_shops(threshold_months: int = 0) -> typing.List[int]:
    df = pd.read_csv("./data/last_sell_shops.csv")
    # shop_id,last_sell_day,last_date_block_num
    last_month = 33
    df = df[df.last_date_block_num < (last_month - threshold_months)]
    return df.shop_id.tolist()


def erase_stop_shops(submission_path: str, shops_to_erase: typing.List[int]):
    logger.info("Erase stop shops")
    """Zero out predictions of shops that stop selling."""
    df_sub_old = pd.read_csv(submission_path)
    df_test = pd.read_csv("data/test.csv")
    assert len(df_test) == len(df_sub_old)
    df_sub_new = df_sub_old.merge(df_test, on="ID")
    df_sub_new.loc[df_sub_new.shop_id.isin(shops_to_erase), "item_cnt_month"] = 0.0
    return df_sub_new.drop(["shop_id", "item_id"], axis=1)


def override_submission(sub_path_src: str, sub_path_dst: str, sub_path_res: str):
    """Override predictions in sub_path_dst by predictions in sub_path_src. Save result
    to sub_path_res."""
    id_col = "ID"
    df_src = pd.read_csv(sub_path_src).astype({"ID": "int32"})
    df_dst = pd.read_csv(sub_path_dst).astype({"ID": "int32"})
    df_dst.set_index(id_col, inplace=True)
    df_dst.update(df_src.set_index(id_col))
    df_dst.reset_index(inplace=True)
    df_dst.to_csv(sub_path_res, index=False)


def create_weighted_average_submission(
    list_submission_paths: typing.List[str],
    weights: typing.Union[typing.List[float], None] = None,
    res_submission_path: str = "./experiments/ensemble.csv",
) -> None:
    assert len(list_submission_paths) >= 2, list_submission_paths
    if weights is None:
        weights = [
            1.0 / len(list_submission_paths) for _ in range(len(list_submission_paths))
        ]
    assert len(list_submission_paths) == len(weights)
    assert sum(weights) == 1, weights
    id_col = "ID"
    pred_col = "item_cnt_month"
    df = pd.read_csv(list_submission_paths[0])
    df[pred_col] = weights[0] * df[pred_col]
    for submisison_path, weight in zip(list_submission_paths[1:], weights[1:]):
        df_2 = pd.read_csv(submisison_path)
        # TODO: support unordered dataframes
        list_1 = df[id_col].tolist()
        list_2 = df_2[id_col].tolist()
        assert list_1 == list_2, [(a, b) for a, b in zip(list_1, list_2) if a != b]

        df[pred_col] += weight * df_2[pred_col]
    df.to_csv(res_submission_path, index=False)


def fix_fallout4(submit_df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Fix fallout4 items")
    items = pd.read_csv("./data/items.csv")
    df_test = pd.read_csv("./data/test.csv")
    submit_df = submit_df.merge(df_test, on="ID")

    fallout4_items = items[items.item_name.str.contains("Fallout 4")].item_id.unique()
    fallout4_digital_items = items[
        (items.item_name.str.contains("Fallout 4")) & (items.item_category_id == 31)
    ].item_id.unique()
    fallout4_non_digital_items = items[
        (items.item_name.str.contains("Fallout 4")) & (items.item_category_id != 31)
    ].item_id.unique()

    submit_df.loc[submit_df["item_id"].isin(fallout4_items), "item_cnt_month"] = 20.0
    submit_df.loc[
        (
            (submit_df["item_id"].isin(fallout4_digital_items))
            & (submit_df.shop_id != 55)
        ),
        "item_cnt_month",
    ] = 0.0
    submit_df.loc[
        (
            (submit_df["item_id"].isin(fallout4_non_digital_items))
            & (submit_df.shop_id == 55)
        ),
        "item_cnt_month",
    ] = 0.0
    return submit_df.drop(["shop_id", "item_id"], axis=1)


def fix_digital(submit_df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Fix digital items")
    items = pd.read_csv("./data/items.csv")
    df_test = pd.read_csv("./data/test.csv")
    submit_df = submit_df.merge(df_test, on="ID")

    cond_digital_items = (
        (items.item_name.str.contains("Цифровая версия"))
        | (items.item_name.str.contains(r"\[Цифровая"))
        | (items.item_category_id.isin([31, 44, 54, 76, 78]))
    )
    cond_mix_items = (cond_digital_items) & (
        (items.item_name.str.contains("ИгроМир 2015"))
        | (items.item_name.str.contains("Комплект предзаказа"))
    )
    digital_items = items[cond_digital_items]
    non_digital_items = items[~cond_digital_items]
    mix_items = items[cond_mix_items]

    # internet shop sells only digital items
    sel_cond = (submit_df["shop_id"] == 55) & (
        submit_df["item_id"].isin(non_digital_items["item_id"])
    )

    submit_df.loc[sel_cond, "item_cnt_month"] = 0.0
    # non-internet shops sell only non-digital or mixed items
    sel_cond = (
        (submit_df.shop_id != 55)
        & (submit_df.item_id.isin(digital_items.item_id))
        & ~(submit_df.item_id.isin(mix_items))
    )

    submit_df.loc[sel_cond, "item_cnt_month"] = 0.0
    return submit_df.drop(["shop_id", "item_id"], axis=1)


def fix_items(submit_df: pd.DataFrame) -> pd.DataFrame:
    raw_test = pd.read_csv("./data/test.csv")
    sub3 = pd.read_csv("./data/submission084269.csv")

    logger.info("Fix news game items")
    for i in raw_test.loc[
        raw_test.item_id.isin([7862, 22102, 2426, 2966, 2427])
    ].ID.values:
        submit_df["item_cnt_month"][i] = sub3["item_cnt_month"][i] / 2

    logger.info("Fix ONE DIRECTION new album items")
    for i in raw_test.loc[raw_test.item_id == 5320].ID.values:
        submit_df["item_cnt_month"][i] = submit_df["item_cnt_month"][i] * 8

    logger.info("Fix Need for Speed(hot game) items")
    for i in raw_test.loc[raw_test.item_id.isin([5268])].ID.values:
        submit_df["item_cnt_month"][i] = sub3["item_cnt_month"][i] * 3

    submit_df["item_cnt_month"] = submit_df["item_cnt_month"].clip(0, 20)

    return submit_df


if __name__ == "__main__":
    xgboost_submission_path = "./submissions/xgboost_submission.csv"
    lgbm_submission_path = "./submissions/lgbm_submission.csv"
    res_submission_path = "./submissions/avg_submission.csv"
    weights = [0.5, 0.5]
    create_weighted_average_submission(
        [xgboost_submission_path, lgbm_submission_path], weights, res_submission_path
    )
