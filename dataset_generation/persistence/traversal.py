"""Shared compact block traversal with explicit PyTables parent lifetimes."""


def iter_sample_blocks(info):
    """Yield blocks in the existing case/group order, retaining the parents."""
    samples = info.root.samples
    for group in samples._f_iter_nodes("Group"):
        for block in group._f_iter_nodes("Group"):
            yield block
