"""Numbered, inference-only EMA snapshots of Sumi-6 alongside rolling checkpoints."""
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

ARCH = 'sumi6-v1'
FIELDS = ('arch', 'step', 'ema', 'split', 'stage', 'val')
NAME = re.compile(r'step_([1-9][0-9]{0,15})\.pt')


def due(step, target):
    """Keep 1,000, each multiple of 5,000, and every explicit training target."""
    return step == 1000 or step % 5000 == 0 or step == target


def numbered(folder):
    """Only final snapshot files are discoverable, sorted by integer step."""
    files = []
    for path in folder.glob('step_*.pt'):
        match = NAME.fullmatch(path.name)
        if match and path.is_file() and not path.is_symlink() and path.stat().st_size:
            files.append((int(match[1]), path))
    return sorted(files)


def checked_step(state):
    if not isinstance(state, dict) or state.get('arch') != ARCH:
        raise ValueError('Expected Sumi-6 weights')
    step = state.get('step')
    if type(step) is not int or not (1 <= step < 10**16):
        raise ValueError('Missing or invalid step')
    if not all(key in state for key in FIELDS) or not isinstance(state['ema'], dict) or not state['ema']:
        raise ValueError('Missing EMA weights or metadata')
    return step


def snapshot(folder, state):
    """Publish a complete file exactly once. Never modify best/latest/last."""
    import torch

    step = checked_step(state)
    dest = folder / f'step_{step}.pt'
    if dest.exists():
        if dest.is_symlink() or not dest.is_file() or dest.stat().st_size == 0:
            raise OSError(f'Invalid snapshot file: {dest}')
        return dest
    with NamedTemporaryFile(dir=folder, suffix='.partial', delete=False) as handle:
        temp = Path(handle.name)
    try:
        # Keep inference weights only. Full training states stay in last.pt.
        torch.save({k: state[k] for k in FIELDS}, temp)
        try:
            if os.name == 'nt':
                # On Windows rename fails when dest already exists.
                os.rename(temp, dest)
            else:
                os.link(temp, dest)
        except FileExistsError:
            if not dest.is_file() or dest.is_symlink() or not dest.stat().st_size:
                raise
    finally:
        temp.unlink(missing_ok=True)
    return dest


def import_existing(root):
    """Recover EMA weights using the actual step from each pre-update file."""
    import torch

    errors = []
    for folder in sorted((root / 'runs').glob('*')):
        if folder.is_symlink() or not folder.is_dir() or not re.fullmatch('[A-Za-z0-9_-]+', folder.name):
            continue
        found = set()
        for filename in ('latest.pt', 'best.pt', 'last.pt'):
            source = folder / filename
            if not source.is_file() or source.is_symlink():
                continue
            try:
                state = torch.load(source, map_location='cpu', weights_only=True)
                step = checked_step(state)
                target = snapshot(folder, state)
                del state
                if step not in found:
                    verified = torch.load(target, map_location='cpu', weights_only=True)
                    if checked_step(verified) != step:
                        raise ValueError('Step in snapshot does not match filename')
                    del verified
                    found.add(step)
                print(f'  {folder.name}/{filename} -> {target.name}', flush=True)
            except Exception as error:
                errors.append(f'{source}: {error}')
        if found:
            print(f'  {folder.name} | ' + ', '.join(str(n) for n, _ in numbered(folder)))
    return errors
