from pathlib import Path
from setuptools import setup, find_packages

# the version lives in acadia_qmsmt/_version.py, so the package can report it at run time
version = {}
exec((Path(__file__).parent / "acadia_qmsmt" / "_version.py").read_text(), version)

setup(
    name='acadia_qmsmt',
    version=version['__version__'],
    packages=find_packages(),  # Auto-detects all submodules and subpackages
    install_requires=[
        'lmfit',
        'uncertainties',
        'ruamel.yaml'
    ]
)