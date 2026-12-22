# About this build

This documentation was built on **2026-12-22 03:09 UTC** from commit 5e5d0ed on branch main, for **voxy 0.0.96** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 5e5d0edf1769013da223fa73e2b1f4ed515c2173 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/voxy       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/voxy                                                               |
| Run          | 50960035323                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 5e5d0edf1769013da223fa73e2b1f4ed515c2173 (in the history of the built commit) |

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

Latest release: 0.0.96, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/voxy && cd voxy
git checkout 5e5d0edf1769013da223fa73e2b1f4ed515c2173
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
