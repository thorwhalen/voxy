# Changelog

## [0.0.108] - 2026-12-28

- Hyphenated words: a verb before its pronoun (Est-ce) is flagged and checked ([#178](https://github.com/thorwhalen/voxy/pull/178))

## [0.0.107] - 2026-12-28

- An mp3 with no length in its first frame has its frames counted ([#177](https://github.com/thorwhalen/voxy/pull/177))

## [0.0.106] - 2026-12-26

- Changelog: a string given as text is spoken as written (behaviour change) ([#176](https://github.com/thorwhalen/voxy/pull/176))

## 0.0.105

**Behaviour change:** a string given as `text` (or a clone `transcript`) is always spoken as written. A path in a string is never opened; before, an absolute path to a file was read and its contents spoken. To speak a file, pass its contents (`path.read_text()`) or an open file. A `Path` object raises a `TypeError`.
