"""One finite task pass, with an actual smaller final update."""


def task_batches(records, batch_size, *, offset=0, updates=None):
    if any(type(x) is not int for x in (records, batch_size, offset)):
        raise ValueError("Task counts, batch size and cursor must be integers")
    if records < 1 or batch_size < 1 or not 0 <= offset < records:
        raise ValueError("No unconsumed tasks remain, or the task cursor/batch is invalid")
    counts = [min(batch_size, records - start) for start in range(offset, records, batch_size)]
    if updates is not None:
        if type(updates) is not int or not 1 <= updates <= len(counts):
            raise ValueError("num_rollout may select a prefix, but cannot wrap around the task dataset")
        counts = counts[:updates]
    return counts
