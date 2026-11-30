"""Dataset-scoped resume and finite rollout batches; never pad with reused tasks."""
import hashlib
import logging
from pathlib import Path

from slime.rollout.data_source import RolloutDataSourceWithBuffer

logger = logging.getLogger(__name__)
DATASET_KEY = "envopt_prompt_data_sha256"


class TaskDataSource(RolloutDataSourceWithBuffer):
    def __init__(self, args):
        super().__init__(args)
        self.task_batch_size = args.rollout_batch_size
        with Path(args.prompt_data).open("rb") as stream:
            self.dataset_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        self.metadata[DATASET_KEY] = self.dataset_sha256

    @property
    def remaining_tasks(self):
        if self.dataset is None or self.buffer:
            raise ValueError("Finite EnvOpt batches require a task dataset without buffered resampling")
        if not 0 <= self.sample_offset <= len(self.dataset):
            raise ValueError("Task cursor is outside the current dataset")
        return len(self.dataset) - self.sample_offset

    def get_samples(self, num_samples):
        count = min(num_samples, self.remaining_tasks)
        if count < 1:
            raise ValueError("Task dataset exhausted; refusing to repeat tasks to fill a batch")
        return super().get_samples(count)

    def load(self, rollout_id=None):
        super().load(rollout_id)
        previous = self.metadata.get(DATASET_KEY)
        if previous != self.dataset_sha256:
            old_offset, old_epoch = self.sample_offset, self.epoch_id
            self.sample_offset = self.epoch_id = 0
            self.buffer.clear()
            self.metadata = {}
            if self.dataset is not None and self.args.rollout_shuffle:
                self.dataset.shuffle(0)
            logger.info("ENVOPT_DATASET_CURSOR reset: changed/legacy dataset, old_offset=%s old_epoch=%s; global sample counters preserved",
                        old_offset, old_epoch)
        else:
            logger.info("ENVOPT_DATASET_CURSOR retained: identical dataset, offset=%s epoch=%s",
                        self.sample_offset, self.epoch_id)
        self.metadata[DATASET_KEY] = self.dataset_sha256

    def save(self, rollout_id):
        self.metadata[DATASET_KEY] = self.dataset_sha256
        super().save(rollout_id)


def generate_rollout(args, rollout_id, data_source, evaluation=False):
    """Use Slime's generator with this update's real task and episode counts.

    RolloutManager passes the same args object onward to its DP scheduler.
    Keep global_batch_size at the actual count until it builds the schedule;
    Megatron receives that count in global_batch_sizes for loss and LR accounting.
    The configured maximum stays on the data source, independent of this tail.
    """
    from slime.rollout.sglang_rollout import generate_rollout as native_generate

    if evaluation:
        return native_generate(args, rollout_id, data_source, evaluation=True)
    if args.partial_rollout or args.dynamic_sampling_filter_path:
        raise ValueError("Finite EnvOpt batches do not resample or reuse partial rollouts")
    count = min(data_source.task_batch_size, data_source.remaining_tasks)
    if count < 1:
        raise ValueError("No tasks remain for the requested RL update")
    args.rollout_batch_size = args.over_sampling_batch_size = count
    args.global_batch_size = count * args.n_samples_per_prompt
    output = native_generate(args, rollout_id, data_source, evaluation=False)
    if len(output.samples) != count or any(len(group) != args.n_samples_per_prompt for group in output.samples):
        raise ValueError("Rollout output differs from the actual task/episode batch")
    return output
