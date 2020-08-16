# export KFC=~/w/kaggle_feature_columns
alias sales_train='2vk; cd $KFC/vk/sales; python3 train.py --submit'

function sales_submit() {
    if [ $# -lt 2 ]; then
        kaggle competitions submit -c competitive-data-science-predict-future-sales -f $1 -m "Message"
    else
        kaggle competitions submit -c competitive-data-science-predict-future-sales -f $1 -m $2
    fi
    echo ''
    echo 'check submissions at https://www.kaggle.com/c/competitive-data-science-predict-future-sales/submissions'
}
