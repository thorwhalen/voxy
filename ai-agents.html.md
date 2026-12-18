# For AI agents

`voxy` ships artifacts for coding agents alongside its code. This page lists
them, says where each lives in the repository, and points at the
machine-readable copies of this documentation.

## Skills

Skills are folders holding a `SKILL.md` (the [Agent Skills](https://agentskills.io) format): a description that tells an agent when to use it and a body with the procedure. Install one into your agent with `gh skill` (any host: `--agent claude-code`, `copilot`, `cursor`, `codex`, `gemini`), or use the copy bundled in the wheel.

### `voxy`

Read first whenever spoken voice must be generated - “use voice X to…”, “use a cloned voice for…”, “have X narrate…”, “say/read this in X’s voice”, voice-over, dubbing, giving characters voices, text-to-speech, which voices we have, cloning or designing a voice - and when making a video, animation, podcast or demo where a character or narrator speaks. voxy is the fleet’s voice-generation facade; never call a TTS SDK directly.

```bash
gh skill install thorwhalen/voxy voxy --agent claude-code
```

Source: [`voxy/data/skills/voxy`](https://github.com/thorwhalen/voxy/tree/HEAD/voxy/data/skills/voxy) (bundled with the pip package).

The bundled skills are also on disk after `pip install voxy`, under the package’s `data/skills/` directory; link them into an agent without network access with `skill link-skills <that directory>`.

## Instruction files

Files agents read before working in this repository.

- [`.claude/CLAUDE.md`](https://github.com/thorwhalen/voxy/tree/HEAD/.claude/CLAUDE.md): read by Claude Code

## Machine-readable documentation

This site publishes the same documentation in forms that fit an agent’s context window:

- [`llms.txt`](https://thorwhalen.github.io/voxy/llms.txt): an index of every page with a one-line description ([llms.txt](https://llmstxt.org) format)
- [`voxy.md`](https://thorwhalen.github.io/voxy/voxy.md): the whole documentation as one Markdown file
- `<page>.html.md`: a rendered Markdown twin of every page, advertised from each page’s `<head>` with `<link rel="alternate" type="text/markdown">`
- [`objects.inv`](https://thorwhalen.github.io/voxy/objects.inv): the Sphinx inventory: a symbol-to-URL index (`sphobjinv convert plain objects.inv -`)
