import pandas as pd

if __name__ == "__main__":
    sales_train = pd.read_csv("./data/sales_train.csv")
    sales_train["datetime"] = pd.to_datetime(sales_train["date"], dayfirst=True)

    # get stop shop
    last_action_shop = sales_train.sort_values(["shop_id", "datetime"]).drop_duplicates(
        subset="shop_id", keep="last"
    )
    # six_month_ago = last_action_shop.datetime.max() - pd.DateOffset(months=6)
    last_action_shop = last_action_shop[
        ["shop_id", "item_id", "date", "date_block_num"]
    ].reset_index(drop=True)
    last_action_shop.columns = [
        "shop_id",
        "item_id",
        "last_sold_day",
        "last_date_block_num",
    ]
    last_action_shop.to_csv("./data/stop_shops.csv", index=False)

    # get stop items
    items_outdate = sales_train.sort_values(["item_id", "datetime"]).drop_duplicates(
        subset="item_id", keep="last"
    )
    # six_month_ago = items_outdate.datetime.max() - pd.DateOffset(months=6)
    items_outdate = items_outdate[
        ["item_id", "shop_id", "date", "date_block_num"]
    ].reset_index(drop=True)
    items_outdate.columns = [
        "item_id",
        "shop_id",
        "last_sold_day",
        "last_date_block_num",
    ]
    items_outdate.to_csv("./data/stop_items.csv", index=False)

    last_sold_shop_item = sales_train.sort_values(
        ["shop_id", "item_id", "datetime"]
    ).drop_duplicates(subset=["shop_id", "item_id"], keep="last")
    last_sold_shop_item = last_sold_shop_item[
        ["shop_id", "item_id", "date", "date_block_num"]
    ].reset_index(drop=True)
    last_sold_shop_item.columns = [
        "shop_id",
        "item_id",
        "last_sold_day",
        "last_date_block_num",
    ]
    last_sold_shop_item.to_csv("./data/last_sold_shop_item.csv", index=False)
