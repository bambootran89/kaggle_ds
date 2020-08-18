# VNPT Kaggle Projects (VK)

A common repo for Kaggle Projects

## Setup

### Add path to this repo

Add the following lines to your shell config file (`~/.bashrc`, `~/.zshrc` or shell of
your choice):

```bash
export VK=<local_path_to_this_git_repo>
alias 2vk='cd $VK; source bashrc; source vk_env/bin/activate; python3 setup.py install'
```

### Create the environment

```bash
cd $VK
python3 -m venv vk_env
source vk_env/bin/active
pip3 install -r requirements.txt
```

Setup [pre-commit](https://pre-commit.com/) to auto format code when creating a git
commit:
```
pre-commit install
```

### Check that everthing is working

#### Small test - Titanic
Verify that everything is working

```
2vk
titanic_train
titanic_submit submissions/keras_submission.csv
```

then check your submission at https://www.kaggle.com/c/titanic/submissions.

NOTE: [kaggle-api](https://github.com/Kaggle/kaggle-api) is required to run the last
command.

#### Big test - Sales

```
2vk
cd vk/sales
bash download_data.sh
sales_train
sales_submit submissions/xgboost_submission.csv
```

check submissions at https://www.kaggle.com/c/competitive-data-science-predict-future-sales/submissions

## Main components

*TODO: add me*

## Repo structure

*TODO: add me*
