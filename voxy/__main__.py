"""
Command line for voxy: voices, speech, local model setup, reference prep, diagnosis pages.

    python -m voxy voices                       # our named voices
    python -m voxy voices --backend say         # a backend's voices
    python -m voxy speak "Hello" --voice ada -o hello.mp3
    python -m voxy setup f5tts chatterbox       # build local models' environments
    python -m voxy setup soulx                  # the singing model (SoulX-Singer)
    python -m voxy speak "Hi" --backend kokoro --voice bf_emma -o hi.wav  # local, no key
    python -m voxy prep ada tape1.m4a tape2.mp3 # clean, cut, transcribe, score clips
    python -m voxy prep ada interview.m4a --speaker dominant  # drop the other voices
    python -m voxy diagnose spec.json --out DIR --publish
    python -m voxy benchmarks docs/benchmarks.md # regenerate the comparison tables/charts
    python -m voxy who-said-what meeting.m4a --transcript t.json -o out.json  # diarize + voice prints
    python -m voxy enrol ada meeting.m4a --turns out.json --cluster "Speaker B" --consent "..."
    python -m voxy voiceprints                  # who is enrolled
    python -m voxy forget ada                   # erase a voice print
"""

import argparse
import json
import subprocess
import sys

from voxy.facade import list_voices, text_to_speech


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="voxy", description=__doc__.splitlines()[1])
    commands = parser.add_subparsers(dest="command", required=True)
    voices = commands.add_parser("voices", help="list voices")
    voices.add_argument("--backend", help="a backend's voices instead of the library")
    speak = commands.add_parser("speak", help="synthesize speech to a file")
    speak.add_argument("text")
    speak.add_argument("--voice", help="library name/alias or the backend's voice")
    speak.add_argument("--backend", help="service to use")
    speak.add_argument("-o", "--output", required=True, help="audio file to write")
    setup = commands.add_parser("setup", help="build local backends' environments")
    setup.add_argument("backends", nargs="*", help="default: all local backends")
    prep = commands.add_parser("prep", help="prepare a voice's reference clips")
    prep.add_argument("voice", help="voice name (clips go to its samples store)")
    prep.add_argument("sources", nargs="+", help="recordings, any format")
    prep.add_argument("--language", help="force the ASR language (e.g. en)")
    prep.add_argument(
        "--denoise",
        default="afftdn",
        help="afftdn, anlmdn, deepfilternet (own env, needs uv) or none",
    )
    prep.add_argument(
        "--speaker",
        help="keep one voice: 'dominant' (whoever speaks most in each recording) "
        "or recordings of the target alone, comma-separated (own env, needs uv)",
    )
    diagnose = commands.add_parser("diagnose", help="render a grid, build its page")
    diagnose.add_argument("spec", help="JSON spec (see voxy.diagnosis.run_spec)")
    diagnose.add_argument("--out", required=True, help="output folder")
    diagnose.add_argument("--publish", action="store_true", help="annals publish it")
    diagnose.add_argument("--session", default=None, help="annals --session name")
    bench = commands.add_parser(
        "benchmarks", help="regenerate a benchmarks doc's tables and charts"
    )
    bench.add_argument("doc", help="Markdown doc with voxy-benchmarks blocks")
    bench.add_argument("--data", help="benchmarks JSON (default: the shipped data)")
    wsw = commands.add_parser(
        "who-said-what", help="speaker-labelled transcript (enrolled voices named)"
    )
    wsw.add_argument("audio")
    wsw.add_argument("--transcript", help="existing transcript (JSON with word times)")
    wsw.add_argument(
        "--turns", help="diarization or who-said-what JSON (skip diarizing)"
    )
    wsw.add_argument("--labels", help="names for this transcript: 'Speaker B=Ada,...'")
    wsw.add_argument("--language", help="transcription language, when transcribing")
    wsw.add_argument("--backend", help="transcription backend, when transcribing")
    wsw.add_argument(
        "--threshold", type=float, help="cosine similarity to name a voice"
    )
    wsw.add_argument(
        "--keep-best",
        action="store_true",
        help="also write each unnamed voice's nearest enrolled person (debugging)",
    )
    wsw.add_argument("--num-speakers", type=int)
    wsw.add_argument("--min-speakers", type=int)
    wsw.add_argument("--max-speakers", type=int)
    wsw.add_argument(
        "-o", "--output", help="write JSON here (.json), and Markdown beside it"
    )
    enrol = commands.add_parser("enrol", help="enrol a person's voice print")
    enrol.add_argument("person", help="the person's acquaint id")
    enrol.add_argument("audio", help="the recording the turns are of")
    enrol.add_argument(
        "--turns", required=True, help="diarization or who-said-what JSON of it"
    )
    enrol.add_argument("--cluster", required=True, help="cluster id or its label")
    enrol.add_argument("--consent", help="consent record (required but for the owner)")
    commands.add_parser("voiceprints", help="list enrolled voice prints")
    forget = commands.add_parser("forget", help="erase a person's voice print")
    forget.add_argument("person")
    args = parser.parse_args(argv)

    if args.command in ("who-said-what", "enrol", "voiceprints", "forget"):
        from voxy.voiceprints import ConsentRequired

        try:
            return _voiceprint_command(args)
        except ConsentRequired as refusal:
            print(f"refused: {refusal}", file=sys.stderr)
            return 3
        except (ValueError, ImportError, OSError, KeyError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2

    if args.command == "benchmarks":
        from voxy.benchmarks import load_benchmarks, render_docs

        for name in render_docs(args.doc, data=load_benchmarks(args.data)):
            print(name)
        return 0

    if args.command == "setup":
        from ps.isolated import build_envs

        from voxy import envs as voxy_envs
        from voxy.local_clone import local_backends
        from voxy.refprep import ASR_ENV
        from voxy.align import ALIGN_ENV
        from voxy.pronounce import PHONEME_ENV
        from voxy.separate import SEPARATION_ENV
        from voxy.speakers import SPEAKER_ENV

        from voxy.singing import singing_backends

        envs = {name: b.env for name, b in local_backends().items()}
        envs.update({name: b.env for name, b in singing_backends().items()})
        envs["asr"] = ASR_ENV
        envs["speaker"] = SPEAKER_ENV
        envs["phonemes"] = PHONEME_ENV
        envs["align"] = ALIGN_ENV
        envs["demucs"] = SEPARATION_ENV
        unknown = [name for name in args.backends if name not in envs]
        if unknown:
            parser.error(f"unknown backends {unknown}; choose from {sorted(envs)}")
        built = build_envs(
            args.backends or list(envs),
            envs,
            env_dir=lambda name: voxy_envs.env_dir(envs[name]),
            build=lambda spec, folder: voxy_envs.ensure_env(spec),
        )
        for name, python in built:
            print(f"{name}\t{python}")
        return 0
    if args.command == "prep":
        from voxy import refprep

        speaker = None
        if args.speaker:
            from voxy import speakers

            target = None
            if args.speaker != "dominant":
                target = speakers.voice_print(args.speaker.split(","))
            speaker = speakers.speaker_filter(target)
        manifest = refprep.prepare_reference(
            args.sources,
            voice=args.voice,
            language=args.language,
            denoise=None if args.denoise == "none" else args.denoise,
            speaker=speaker,
        )
        # Every run is kept; report the latest run of each source (what consumers use).
        print(json.dumps(refprep.summarize(refprep.latest_runs(manifest))))
        for clip in refprep.best_references(manifest):
            print(f"{clip['key']}\t{clip['duration']}\t{clip['score']}\t{clip['text']}")
        return 0
    if args.command == "diagnose":
        from voxy.diagnosis import run_spec

        with open(args.spec) as f:
            spec = json.load(f)
        page = run_spec(spec, args.out)
        print(page)
        if args.publish:
            cmd = [
                "annals",
                "publish",
                str(page.parent),
                "--title",
                spec.get("title", "Voice diagnosis"),
            ]
            if args.session:
                cmd += ["--session", args.session]
            subprocess.run(cmd, check=True)
        return 0

    if args.command == "voices":
        for v in list_voices(args.backend):
            extra = v.labels or {}
            if args.backend is None:
                print(
                    f"{v.name}\t{', '.join(extra.get('aliases', []))}\t{', '.join(extra.get('backends', []))}"
                )
            else:
                print(f"{v.voice_id}\t{v.name}\t{v.description}")
    else:
        speech = text_to_speech(
            args.text, args.voice, backend=args.backend, output_path=args.output
        )
        print(f"{args.output}\t{speech.backend}\t{speech.voice}\t{speech.format}")
    return 0


def _voiceprint_command(args) -> int:
    from voxy import voiceprints

    if args.command == "voiceprints":
        store = voiceprints.voiceprints_store()
        for person in store:
            r = store[person]
            print(
                f"{person}\t{r.get('name')}\t{r.get('seconds')}s\t{len(r.get('sources', {}))} sources"
            )
        return 0
    if args.command == "forget":
        print("forgotten" if voiceprints.forget(args.person) else "not enrolled")
        return 0
    if args.command == "enrol":
        with open(args.turns) as f:
            turns = json.load(f)
        record = voiceprints.enrol_from_turns(
            args.person, args.audio, turns, args.cluster, consent=args.consent
        )
        print(
            f"{record['person']}\t{record['name']}\t{record['seconds']}s\t{len(record['sources'])} sources"
        )
        return 0
    try:
        from scribed import diarize as sd
        from scribed.tools import parse_labels
    except ImportError as e:
        raise ImportError(
            f"who-said-what needs scribed: {voiceprints.WHO_INSTALL_HINT}"
        ) from e

    if args.output:
        sd.check_output_path(args.output)  # before any work
    turns = None
    if args.turns:
        with open(args.turns) as f:
            turns = json.load(f)
    options = {
        k: v
        for k, v in vars(args).items()
        if k in ("language", "backend", "num_speakers", "min_speakers", "max_speakers")
        and v is not None
    }
    if args.threshold is not None:
        options["threshold"] = args.threshold
    result = voiceprints.who_said_what(
        args.audio,
        transcript=args.transcript,
        turns=turns,
        labels=parse_labels(args.labels),
        keep_best=args.keep_best,
        **options,
    )
    if args.output:
        print("\n".join(str(p) for p in sd.write_outputs(result, args.output)))
    else:
        print(sd.turns_markdown(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
