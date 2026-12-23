# About this build

This documentation was built on **2026-12-23 14:03 UTC** from commit 4fcc4b3 on branch main, for **voxy 0.0.101** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.101) is behind the latest release on PyPI (0.0.102): `pip install voxy` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 4fcc4b3a263a89c9aeb93241083cf02787fe695c |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/voxy       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/voxy                                                               |
| Run          | 51350231709                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 4fcc4b3a263a89c9aeb93241083cf02787fe695c (in the history of the built commit) |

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

Latest release: 0.0.102, newer than the documented version (0.0.101).

## Reproduce

```bash
git clone https://github.com/thorwhalen/voxy && cd voxy
git checkout 4fcc4b3a263a89c9aeb93241083cf02787fe695c
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
