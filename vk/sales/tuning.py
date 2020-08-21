from vk.base.pipelines import BasePipeline
from vk.utils import utils
from vk.utils.utils import get_args


class TuningPipeline(BasePipeline):
    def _create_submission(self):
        pass


def main(args):
    exp_name = "xgboost"
    run_name = "tuning"
    pipeline = TuningPipeline(args.config)

    if args.load_name:
        pipeline.load_model(utils.get_model_path(exp_name, run_name, args.load_name))
    pipeline.hyperparam_tuning(args.tuning, exp_name, run_name, args.save_name)


if __name__ == "__main__":
    args = get_args()
    main(args)
