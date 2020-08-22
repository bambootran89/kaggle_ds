from vk.base.pipelines import BasePipeline
from vk.utils import utils


class TuningPipeline(BasePipeline):
    def _create_submission(self, name):
        pass


def main(args):
    pipeline = TuningPipeline(args.config)

    if args.load_name:
        pipeline.load_model(utils.get_model_path(pipeline.model_dir, args.load_name))
    pipeline.hyperparam_tuning(args.tuning, args.save_name)


if __name__ == "__main__":
    args = utils.get_args()
    main(args)
