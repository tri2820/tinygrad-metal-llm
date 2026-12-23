#!/bin/sh
# Clone tinygrad, build a venv, install tinygrad editable + numpy.
set -e
cd "$(dirname "$0")"
[ -d upstream ] || git clone --depth 1 https://github.com/tinygrad/tinygrad.git upstream
uv venv --python 3.12 .venv
uv pip install -e ./upstream numpy jinja2 --python .venv/bin/python
