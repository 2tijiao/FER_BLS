from __future__ import print_function, absolute_import

__all__ = ['accuracy']


def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k.

    Compatible with torch==1.8.1 (CUDA or CPU). Uses reshape instead of view
    to avoid errors on non-contiguous tensors (common on CUDA).
    """
    maxk = max(topk)
    batch_size = target.size(0)

    # output: (N, C)
    _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)  # (N, maxk)
    pred = pred.t().contiguous()  # (maxk, N)

    # target: (N,) -> (1, N) -> expand to (maxk, N)
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))

    res = []
    for k in topk:
        # correct[:k] may be non-contiguous; reshape is safe
        correct_k = correct[:k].reshape(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size).item())

    return res
