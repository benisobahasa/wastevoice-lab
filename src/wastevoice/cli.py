from __future__ import annotations

import argparse

from . import __version__, acoustics


def _cmd_rt60(args) -> int:
    ir, sr = acoustics.load_mono(args.file)
    res = acoustics.analyze_ir(ir, sr)

    def show(v, unit=""):
        return "n/a (decay too short or too noisy)" if v is None else f"{v:.3f}{unit}"

    print(f"file            : {args.file}")
    print(f"RT60 (T20)      : {show(res.rt60_t20, ' s')}")
    print(f"RT60 (T30)      : {show(res.rt60_t30, ' s')}")
    print(f"DRR             : {show(res.drr_db, ' dB')}")
    print(f"decay range     : {res.dynamic_range_db:.1f} dB")
    if args.bands:
        for fc, v in acoustics.octave_band_rt60(ir, sr).items():
            print(f"  {fc:>5} Hz RT60 : {show(v, ' s')}")
    return 0


def _cmd_run(args) -> int:
    from .asr import whisper_transcriber
    from .experiment import run

    asr = whisper_transcriber(args.model, device=args.device)
    print("summary written to", run(args.conditions, args.utterances, asr, args.out, args.baseline))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="wastevoice", description="Acoustic treatment vs. ASR accuracy toolkit")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("rt60", help="estimate RT60/DRR from a recorded clap or impulse response")
    r.add_argument("file")
    r.add_argument("--bands", action="store_true", help="also print octave-band RT60")
    r.set_defaults(func=_cmd_rt60)

    e = sub.add_parser("run", help="run a full experiment from conditions.csv + utterances.csv")
    e.add_argument("--conditions", required=True)
    e.add_argument("--utterances", required=True)
    e.add_argument("--model", default="small", help="Whisper size: tiny/base/small/medium/large-v3")
    e.add_argument("--device", default="cpu")
    e.add_argument("--baseline", default="baseline", help="name of the untreated condition")
    e.add_argument("--out", default="results")
    e.set_defaults(func=_cmd_run)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
