# About this build

This documentation was built on **2026-12-26 13:08 UTC** from commit af01869 on branch main, for **voxy 0.0.104** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.104) is behind the latest release on PyPI (0.0.105): `pip install voxy` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | af018699a0e039e1f4c0f646d23f5794550de5ae |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/voxy       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/voxy                                                               |
| Run          | 51951882316                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | af018699a0e039e1f4c0f646d23f5794550de5ae (in the history of the built commit) |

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

Latest release: 0.0.105, newer than the documented version (0.0.104).

## Reproduce

```bash
git clone https://github.com/thorwhalen/voxy && cd voxy
git checkout af018699a0e039e1f4c0f646d23f5794550de5ae
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
