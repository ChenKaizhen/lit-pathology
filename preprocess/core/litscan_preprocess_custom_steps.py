"""Load trusted custom preprocessing functions from configured scripts."""
import hashlib
import inspect
from pathlib import Path
import sys
from types import ModuleType

from ..config.litscan_preprocess_config import configure_steps


def load_custom_steps(cfg):
    configure_steps(cfg, Path.cwd())
    functions = {}
    for step in cfg.custom_steps:
        path = Path(step['script'])
        try:
            source = path.read_bytes()
            digest = hashlib.sha256(source).hexdigest()
            path_digest = hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:16]
            module_name = f'_litscan_custom_{path_digest}_{digest}'
            module = ModuleType(module_name)
            module.__file__ = str(path)
            previous = sys.modules.get(module_name)
            sys.modules[module_name] = module
            try:
                exec(compile(source, str(path), 'exec'), module.__dict__)
                function = getattr(module, step['function'])
                if not callable(function):
                    raise TypeError('configured function is not callable')
                inspect.signature(function).bind(None, 1.0, params={}, context={})
            except BaseException:
                if previous is None:
                    del sys.modules[module_name]
                else:
                    sys.modules[module_name] = previous
                raise
        except Exception as error:
            raise ValueError(f"Cannot load custom step {step['id']}: {error}") from error
        step['source_sha256'] = digest
        functions[step['id']] = function
    return functions