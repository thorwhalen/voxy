# About this build

This documentation was built on **2026-12-28 09:45 UTC** from commit da9ab4c on branch main, for **voxy 0.0.107** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | da9ab4c88210b73cc88d0d73c5c63de54126fb51 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/voxy       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/voxy                                                               |
| Run          | 52268581297                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | dfbede786eefeb595d406bfc55ce14cdf5fe93b4 (in the history of the built commit) |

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

Latest release: 0.0.107, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/voxy && cd voxy
git checkout da9ab4c88210b73cc88d0d73c5c63de54126fb51
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
