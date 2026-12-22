# About this build

This documentation was built on **2026-12-22 01:31 UTC** from commit a8c1869 on branch main, for **voxy 0.0.95** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.0.95) is behind the latest release on PyPI (0.0.96): `pip install voxy` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | a8c18692a85d2aa407aca2f03641195dcc017290 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/voxy       |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/voxy                                                               |
| Run          | 50944948488                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | a8c18692a85d2aa407aca2f03641195dcc017290 (in the history of the built commit) |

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

Latest release: 0.0.96, newer than the documented version (0.0.95).

## Reproduce

```bash
git clone https://github.com/thorwhalen/voxy && cd voxy
git checkout a8c18692a85d2aa407aca2f03641195dcc017290
pip install "epythet==0.2.26"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
