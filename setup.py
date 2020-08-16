from setuptools import find_packages, setup

with open("README.rst") as f:
    readme = f.read()

with open("LICENSE") as f:
    license = f.read()

setup(
    name="vk",
    version="0.1",
    description="VNPT Kaggle projects",
    long_description=readme,
    author="Tiep Vu",
    author_email="vuhuutiep@gmail.com",
    url="https://gitlab.com/tiepvupsu/vnpt_kaggle",
    license=license,
    packages=find_packages(exclude=("tests", "docs")),
)
