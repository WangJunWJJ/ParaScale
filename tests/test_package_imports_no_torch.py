# -*- coding: utf-8 -*-
# @Time : 2026/11/28 上午10:00
# @Author : Wang Jun
# @Email: wj_xd@foxmail.com

"""Fresh-process checks for the lazy public package API."""

import importlib
import subprocess
import sys
import textwrap

import pytest

NO_TORCH = """
import importlib.abc
import sys

class NoTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise ModuleNotFoundError('torch deliberately unavailable')

sys.meta_path.insert(0, NoTorch())
"""


def _fresh(source):
    result = subprocess.run(
        [sys.executable, "-B", "-c", NO_TORCH + textwrap.dedent(source)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize("module", ["parascale", "parascale.core.files"])
def test_simple_import_does_not_load_runtime_or_workloads(module):
    _fresh(f"""
        import importlib
        package = importlib.import_module({module!r})
        loaded = {{name for name in sys.modules if name.startswith('parascale.')}}
        assert not any(name.startswith(('parascale.runtime', 'parascale.workloads',
                                       'parascale.strategy', 'parascale.data'))
                       for name in loaded), sorted(loaded)
        assert len(loaded) <= 3, sorted(loaded)
        assert 'torch' not in sys.modules
    """)


@pytest.mark.parametrize("module", ["parascale", "parascale.core"])
def test_dir_and_unknown_attributes_do_not_resolve_exports(module):
    _fresh(f"""
        import importlib
        package = importlib.import_module({module!r})
        before = set(sys.modules)
        assert set(package.__all__) <= set(dir(package))
        assert not any(name in vars(package) for name in package.__all__)
        try:
            getattr(package, 'not_a_parascale_export')
        except AttributeError as error:
            assert 'not_a_parascale_export' in str(error)
        else:
            raise AssertionError('unknown attribute accepted')
        assert set(sys.modules) == before
    """)


# Frozen pre-refactor API fingerprints: ordered names and defining objects.
# These avoid duplicating the production module-routing table in the tests.
@pytest.mark.parametrize(
    "module,names_digest,objects_digest",
    [
        ("parascale",
         "c86f68e7be8ba7d44c459e0308b7dc74e2433aa08fa2974065fb320befc5a081",
         "79d22b39c9c3770dbd12e7b394debb0b5bca343020ac5b3c3fc9974837e8fe38"),
        ("parascale.core",
         "90cc482fee369c029038f553481ac2b749d7ac08c75a901bb3ed442626afb300",
         "e2045d19c1057dd85cdca97d33dc3e177ef763b94313de35afbc85ed451622f5"),
    ],
)
def test_every_export_preserves_original_identity(module, names_digest, objects_digest):
    _fresh(f"""
        import hashlib
        import importlib
        import json
        package = importlib.import_module({module!r})
        digest = lambda value: hashlib.sha256(json.dumps(value).encode()).hexdigest()
        assert digest(package.__all__) == {names_digest!r}, package.__all__
        fingerprint = []
        for name in package.__all__:
            obj = getattr(package, name)
            owner = getattr(obj, '__module__', None)
            original_name = getattr(obj, '__name__', None)
            fingerprint.append((name, owner, original_name))
            if owner is not None:
                assert obj is getattr(importlib.import_module(owner), original_name), name
            assert vars(package)[name] is obj, name
            assert getattr(package, name) is obj, name
        assert digest(fingerprint) == {objects_digest!r}, fingerprint
        namespace = {{}}
        exec('from ' + {module!r} + ' import *', namespace)
        for name in package.__all__:
            assert namespace[name] is getattr(package, name), name
        assert 'torch' not in sys.modules
    """)


def test_version_and_schema_constants_preserve_identity():
    _fresh("""
        import parascale
        from parascale import _version
        from parascale.configuration import schema
        assert parascale.__version__ is _version.__version__
        assert parascale.PUBLIC_API_VERSION is _version.PUBLIC_API_VERSION
        assert parascale.CURRENT_CONFIG_SCHEMA_VERSION is schema.CURRENT_CONFIG_SCHEMA_VERSION
    """)


@pytest.mark.parametrize("module,name", [
    (module, name)
    for module in ("parascale", "parascale.core")
    for name in importlib.import_module(module).__all__
])
def test_each_export_can_be_the_first_access(module, name):
    _fresh(f"""
        import importlib
        package = importlib.import_module({module!r})
        obj = getattr(package, {name!r})
        assert vars(package)[{name!r}] is obj
        assert 'torch' not in sys.modules
    """)


@pytest.mark.parametrize("module,name", [
    ("parascale", "ParaScaleConfig"),
    ("parascale.core", "DeviceSpec"),
])
def test_export_is_cached_without_another_import(module, name):
    _fresh(f"""
        import importlib
        package = importlib.import_module({module!r})
        assert {name!r} not in vars(package)
        obj = getattr(package, {name!r})
        def unexpected_import(*args, **kwargs):
            raise AssertionError('cached export tried to import again')
        package._import_module = unexpected_import
        assert getattr(package, {name!r}) is obj
        assert vars(package)[{name!r}] is obj
        assert importlib.import_module({module!r}) is package
    """)


@pytest.mark.parametrize("modules", [
    ["parascale.core.files", "parascale.checkpoint", "parascale.runtime"],
    ["parascale.runtime", "parascale.workloads", "parascale.core.files"],
    ["parascale.workloads", "parascale.configuration", "parascale.cli"],
    ["parascale.core.cluster", "parascale.strategy", "parascale.config"],
    ["parascale.reporting", "parascale.runtime", "parascale.cli"],
])
def test_import_order_preserves_public_objects(modules):
    _fresh(f"""
        import importlib
        for module in {modules!r}:
            importlib.import_module(module)
        import parascale
        from parascale.core.cluster import DeviceSpec
        from parascale.runtime.training.engine import TrainEngine
        from parascale.data.multimodal.batch import VlmLoraSpec
        assert parascale.DeviceSpec is DeviceSpec
        assert parascale.TrainEngine is TrainEngine
        assert parascale.VlmLoraSpec is VlmLoraSpec
        assert 'torch' not in sys.modules
    """)


@pytest.mark.parametrize("arguments", [["--version"], ["--help"], ["smoke", "--help"]])
def test_cli_entrypoint_without_torch(arguments):
    output = _fresh(f"""
        import runpy
        sys.argv = ['parascale.cli', *{arguments!r}]
        runpy.run_module('parascale.cli', run_name='__main__')
    """)
    assert "parascale" in output.lower()
