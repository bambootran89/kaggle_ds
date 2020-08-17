# add export VK=<path to the project folder> to your bash config file.
alias titanic_train='2vk; cd $VK/vk/titanic; python3 train.py --submit'

function titanic_submit() {
    if [ $# -lt 2 ]; then
        kaggle competitions submit -c titanic -f $1 -m "Message"
    else
        kaggle competitions submit -c titanic -f $1 -m $2
    fi
    echo ''
    echo 'check submissions at https://www.kaggle.com/c/titanic/submissions'
}

alias sales_train='2vk; cd $VK/vk/sales; python3 train.py --submit'

function sales_submit() {
    if [ $# -lt 2 ]; then
        kaggle competitions submit -c competitive-data-science-predict-future-sales -f $1 -m "Message"
    else
        kaggle competitions submit -c competitive-data-science-predict-future-sales -f $1 -m $2
    fi
    echo ''
    echo 'check submissions at https://www.kaggle.com/c/competitive-data-science-predict-future-sales/submissions'
}
