"""Gear-assembly inspection - Vinfotech CV case study 1.

    python inspect.py --image path/to/image.png
    python inspect.py --folder path/to/folder
    python inspect.py --calibrate          # rebuild the model from the good references

The brief asks for this file name, but `inspect` is also a Python standard-library
module (imported by numpy, dataclasses, ...).  So this file is only a launcher:
  * run as a script  -> start the CLI in assembly/cli.py, with this folder moved to
                        the END of sys.path so the real stdlib `inspect` wins;
  * imported as `inspect` by accident (e.g. a Python started in this folder)
                     -> load and become the real standard-library module.
"""
import os
import sys

if __name__ == "__main__":
    _HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path = [p for p in sys.path if os.path.abspath(p or os.curdir) != _HERE] + [_HERE]
    from assembly.cli import main

    main()
else:
    import importlib.util
    import sysconfig

    _spec = importlib.util.spec_from_file_location(
        "inspect", os.path.join(sysconfig.get_paths()["stdlib"], "inspect.py"))
    _real = importlib.util.module_from_spec(_spec)
    sys.modules["inspect"] = _real
    _spec.loader.exec_module(_real)
    globals().update({k: v for k, v in _real.__dict__.items() if k not in ("__name__", "__file__", "__spec__")})
