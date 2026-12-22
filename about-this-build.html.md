# About this build

This documentation was built on **2026-12-22 19:59 UTC** from commit 0c940ed on branch main, for **voxy 0.0.100** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.100) is ahead of the latest release on PyPI (0.0.99): these docs describe unreleased code.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 0c940ed99b6a36094a5accf0e0c328af44c1fafd |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/voxy       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/voxy                                                               |
| Run          | 51155160422                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 8cd4e79ad924e6acfb1cc1fe9387caf3019a9e11 (in the history of the built commit) |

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

Latest release: 0.0.99, older than the documented version (0.0.100).

## Reproduce

```bash
git clone https://github.com/thorwhalen/voxy && cd voxy
git checkout 0c940ed99b6a36094a5accf0e0c328af44c1fafd
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
