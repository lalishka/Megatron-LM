# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Synchronous checkpoint I/O for CPU layout and resharding regression tests."""

from pathlib import Path

import pytest
import torch.distributed as dist

from megatron.core import dist_checkpointing


@pytest.fixture(scope="session")
def cpu_default_process_group():
    """Borrow WORLD or own a Gloo default group for CPU DCP tests."""
    created = not dist.is_initialized()
    if created:
        dist.init_process_group(backend="gloo")
    group = dist.group.WORLD
    yield group
    if created and dist.is_initialized() and dist.group.WORLD is group:
        dist.destroy_process_group(group)


def save_cpu_checkpoint(state, tmp_path: Path, name="checkpoint", *, content_metadata=None) -> Path:
    """Write a shared CPU checkpoint with the normal DCP integrity checks."""
    paths = [str(tmp_path / name) if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(paths, src=0)
    directory = Path(paths[0])
    if dist.get_rank() == 0:
        directory.mkdir()
    dist.barrier()
    dist_checkpointing.save(state, directory, content_metadata=content_metadata)
    dist.barrier()
    return directory
