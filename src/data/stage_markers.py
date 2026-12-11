"""Hash-bound stage manifests; never trust a marker without its dependencies."""
import hashlib
import json
import os
import uuid
from pathlib import Path
from src.feature_contract import CONTRACT_VERSION


def atomic_json(path, value, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(temporary, path)
    else:
        # A hard link publishes the complete file without overwriting a competing writer.
        os.link(temporary, path)
        temporary.unlink()


def file_hash(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'Required input file missing: {path}')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def signature(inputs, config, code_files):
    return {'inputs': {str(Path(p).resolve()): file_hash(p) for p in inputs},
            'code': {str(Path(p).resolve()): file_hash(p) for p in code_files}, 'config': config}


def write_marker(path, inputs, outputs, config, code_files, run_id):
    if not run_id:
        raise ValueError('run_id is required')
    if not inputs or not outputs or not code_files:
        raise ValueError('Markers require inputs, outputs and code evidence')
    marker = {'marker_version': '2.1', 'contract_version': CONTRACT_VERSION,
              'run_id': run_id, 'signature': signature(inputs, config, code_files),
              'outputs': {str(Path(p).resolve()): file_hash(p) for p in outputs}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f'Refusing to overwrite marker: {path}')
    atomic_json(path, marker)
    return marker


def verify_marker(path, inputs, config, code_files, run_id=None):
    marker = json.loads(Path(path).read_text(encoding='utf-8'))
    if marker.get('marker_version') != '2.1' or marker.get('contract_version') != CONTRACT_VERSION or not marker.get('outputs'):
        raise ValueError('Missing or stale marker evidence')
    if run_id is not None and marker['run_id'] != run_id:
        raise ValueError('Audit run ID does not match')
    if marker['signature'] != signature(inputs, config, code_files):
        raise ValueError('Stage inputs, code, or configuration changed')
    if any(file_hash(path) != expected for path, expected in marker['outputs'].items()):
        raise ValueError('Stage output changed')
    return marker


def checkpoint_chunks(directory, chunks, process, inputs, config, code_files, run_id, interrupt_after=None):
    """Resume immutable, individually hash-bound chunks; publish completion last.

    `chunks` is an ordered sequence; config must identify its partitioning. A failed
    chunk has no marker and is never reused. The callback returns JSON data.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index, chunk in enumerate(chunks):
        output, marker = directory/f'{index:06d}.json', directory/f'{index:06d}.marker.json'
        chunk_config = dict(config, chunk_index=index, chunk_count=len(chunks))
        if marker.exists():
            verify_marker(marker, inputs, chunk_config, code_files, run_id)
        else:
            if output.exists():
                raise ValueError('Uncommitted chunk output; preserve it and start a new run')
            atomic_json(output, process(chunk))
            write_marker(marker, inputs, [output], chunk_config, code_files, run_id)
        outputs.extend([output, marker])
        if interrupt_after == index + 1:
            raise InterruptedError('Interrupted inside stage after committed chunk')
    complete = directory/'complete.json'
    if complete.exists():
        verify_marker(complete, inputs, config, code_files, run_id)
    else:
        write_marker(complete, inputs, outputs, config, code_files, run_id)
    return [json.loads((directory/f'{i:06d}.json').read_text()) for i in range(len(chunks))]


def verify_dependencies(dependencies, run_id):
    for spec in dependencies:
        verify_marker(spec['path'], spec['inputs'], spec['config'], spec['code_files'], run_id)
