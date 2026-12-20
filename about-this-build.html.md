# About this build

This documentation was built on **2026-12-20 09:01 UTC** from commit 35f5ee1 on branch main, for **voxy 0.0.90** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.90) is ahead of the latest release on PyPI (0.0.89): these docs describe unreleased code.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 35f5ee180f771dc6446134ac9d7d3d746e898926 |
| Branch              | main                                     |
| Tags at this commit | 0.0.90                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/voxy       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/voxy                                                               |
| Run          | 50604667320                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | fa786f559cc3004f74b9d6ee1ddc36212e617ee8 (in the history of the built commit) |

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

Latest release: 0.0.89, older than the documented version (0.0.90).

## Reproduce

```bash
git clone https://github.com/thorwhalen/voxy && cd voxy
git checkout 35f5ee180f771dc6446134ac9d7d3d746e898926
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
