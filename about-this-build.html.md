# About this build

This documentation was built on **2026-12-20 21:41 UTC** from commit 3c633b3 on branch main, for **voxy 0.0.90** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.90) is behind the latest release on PyPI (0.0.91): `pip install voxy` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 3c633b3fd83ebb8813e8d0186201c4dbd0aaf270 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/voxy       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/voxy                                                               |
| Run          | 50683418950                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 3c633b3fd83ebb8813e8d0186201c4dbd0aaf270 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.26  |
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

Latest release: 0.0.91, newer than the documented version (0.0.90).

## Reproduce

```bash
git clone https://github.com/thorwhalen/voxy && cd voxy
git checkout 3c633b3fd83ebb8813e8d0186201c4dbd0aaf270
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
