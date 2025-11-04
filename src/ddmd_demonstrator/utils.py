"""Module containing utility functions."""

from collections.abc import Iterable, Sequence
from ddmd_demonstrator.dataset import DemonstratorDataset


def batch[T_in, T_out](
    dataset: DemonstratorDataset[T_in, T_out], batchsize: int, drop_last: bool = False
) -> Iterable[tuple[Sequence[T_in], Sequence[T_out]]]:
    """Create batches of size n from an iterable of 2-tuples.

    Args:
        dataset: dataset to create batches from
        batchsize: size of all batches. The last batch can be smaller if `drop_last` is
                   set to True
        drop_last: wether to allow one smaller batch or drop it

    Yields:
        tuples of lists of T_in and T_out

    Raises:
        ValueError: if batchsize is not positive
    """
    if batchsize <= 0:
        msg = f"batchsize must be positive but was {batchsize}"
        raise ValueError(msg)

    accs: tuple[list[T_in], list[T_out]] = ([], [])
    for it0, it1 in dataset:
        accs[0].append(it0)
        accs[1].append(it1)

        if len(accs[0]) == batchsize:
            yield accs
            accs = ([], [])

    if not drop_last:
        yield accs
