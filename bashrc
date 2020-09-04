# add these two lines to your shell config file
# export VK=<path to the project folder>
# alias 2vk='cd $VK; source bashrc; source vk_env/bin/activate; python3 setup.py install'

alias vk_flake8='2vk; flake8 vk/ tests/; cd -'
alias vk_mypy='2vk; mypy vk --ignore-missing-imports; cd -'
alias vk_test='2vk; python3 -m pytest -s tests/; cd -'
alias vk_build_proto='2vk; cd vk/utils/; protoc -I=./ --python_out=./ config.proto tuning_config.proto; cd ../../'


# TODO (tiep): fix aliases in https://gitlab.com/vnpt_kaggle_competitions/vnpt_kaggle_ds/-/merge_requests/22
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

alias sales_tune='2vk; cd $VK/vk/sales; python3 tuning.py --config_dir configs/xgb_config.json --save_name phase_1 --tuning_dir configs/xgb_tuning/config_1.json; cd -'
