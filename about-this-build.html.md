# About this build

This documentation was built on **2026-12-24 02:56 UTC** from commit 15dca77 on branch main, for **voxy 0.0.103** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.103) is behind the latest release on PyPI (0.0.104): `pip install voxy` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 15dca7766e2d6b32901478f31c78b97c8a3b26ad |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/voxy       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/voxy                                                               |
| Run          | 51495596204                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 15dca7766e2d6b32901478f31c78b97c8a3b26ad (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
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

Latest release: 0.0.104, newer than the documented version (0.0.103).

## Reproduce

```bash
git clone https://github.com/thorwhalen/voxy && cd voxy
git checkout 15dca7766e2d6b32901478f31c78b97c8a3b26ad
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
