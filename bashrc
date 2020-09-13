# add these two lines to your shell config file
# export VK=<path to the project folder>
# alias 2vk='cd $VK; source bashrc; source vk_env/bin/activate; python3 setup.py install'

alias vk_flake8='2vk; flake8 vk/ tests/; cd -'
alias vk_mypy='2vk; mypy vk --ignore-missing-imports; cd -'
alias vk_test='2vk; python3 -m pytest -s tests/; cd -'
alias vk_build_proto='2vk; protoc -I=./ --python_out=./ ./vk/utils/protos/*.proto;'
alias train_adfraud='2vk; protoc -I=./ --python_out=./ ./vk/utils/protos/*.proto; cd $VK/vk/adfraud; python3 official_trainings.py;'

# TODO deprecate in favor of vk_train
alias titanic_train='2vk; cd $VK/vk/titanic; python3 official_trainings.py --submit'

function titanic_submit() {
    if [ $# -lt 2 ]; then
        kaggle competitions submit -c titanic -f $1 -m "Message"
    else
        kaggle competitions submit -c titanic -f $1 -m $2
    fi
    echo ''
    echo 'check submissions at https://www.kaggle.com/c/titanic/submissions'
}

# TODO: can we remove --submit?
# TODO deprecate in favor of vk_train
alias sales_train='2vk; cd $VK/vk/sales; python3 official_trainings.py --submit'

function sales_submit() {
    if [ $# -lt 2 ]; then
        kaggle competitions submit -c competitive-data-science-predict-future-sales -f $1 -m "Message"
    else
        kaggle competitions submit -c competitive-data-science-predict-future-sales -f $1 -m $2
    fi
    echo ''
    echo 'check submissions at https://www.kaggle.com/c/competitive-data-science-predict-future-sales/submissions'
}

function adfraud_submit() {
    if [ $# -lt 2 ]; then
        kaggle competitions submit -c talkingdata-adtracking-fraud-detection -f $1 -m "Message"
    else
        kaggle competitions submit -c talkingdata-adtracking-fraud-detection -f $1 -m $2
    fi
    echo ''
    echo 'check submissions at https://www.kaggle.com/c/talkingdata-adtracking-fraud-detection/submissions'
}


alias sales_tune='2vk; cd $VK/vk/sales; python3 tuning.py --config_dir configs/xgb_config.json --save_name phase_1 --tuning_dir configs/xgb_tuning/config_1.json; cd -'


function new_project () {
    2vk;
    cd vk;
    mkdir $1;
    cd $1;
    mkdir configs data data_tiny
    touch __init__.py data_loaders.py model_wrappers.py official_trainings.py
    touch pipelines.py
}

function vk_train () {
    2vk;
    cd $VK/vk/$1; python3 official_trainings.py
}
