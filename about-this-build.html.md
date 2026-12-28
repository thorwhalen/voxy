# About this build

This documentation was built on **2026-12-28 09:48 UTC** from commit 00267b8 on branch main, for **voxy 0.0.107** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.107) is behind the latest release on PyPI (0.0.108): `pip install voxy` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 00267b8ed1b62e348a5498b86f4f81e937ef8f3a |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/voxy       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/voxy                                                               |
| Run          | 52269084197                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 00267b8ed1b62e348a5498b86f4f81e937ef8f3a (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #00658b                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.108, newer than the documented version (0.0.107).

## Reproduce

```bash
git clone https://github.com/thorwhalen/voxy && cd voxy
git checkout 00267b8ed1b62e348a5498b86f4f81e937ef8f3a
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
