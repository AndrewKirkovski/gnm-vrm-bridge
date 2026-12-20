"""Windows launcher. Run without options to open the desktop app."""

import argparse
import json
import sys
import threading
from pathlib import Path

from bridge import VERSION
from bridge.models import HOME, ensure


def main():
    parser = argparse.ArgumentParser(description="GNM VRM Bridge")
    parser.add_argument("--models", type=Path, default=HOME / "models")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--backend", choices=["CPU", "DirectML"], default="DirectML")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--port", type=int, default=39539)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--download", action="store_true")
    mode.add_argument("--import-pack", type=Path)
    mode.add_argument("--benchmark", action="store_true")
    mode.add_argument("--live-test", type=int, metavar="SECONDS")
    args = parser.parse_args()

    def report(msg):
        if sys.stdout:
            print(msg, flush=True)

    try:
        if args.self_test:
            import onnxruntime as rt

            from bridge.live import DEFAULTS
            from bridge.motion import Motion, packet
            from bridge.ui import App

            app = App(args.models)
            app.withdraw()
            app.update_idletasks()
            app.destroy()
            packet(*Motion("ARKit", DEFAULTS).update(None), False)
            result = {"providers": rt.get_available_providers(), "version": VERSION}
        elif args.download or args.import_pack:
            ensure(args.models, report, download=args.download, archive=args.import_pack)
            result = {"verified": True}
        elif args.benchmark or args.live_test is not None:
            from bridge.live import live, settings
            from bridge.tracking import Tracker, benchmark

            ensure(args.models, report)
            if args.benchmark:
                result = benchmark(Tracker(args.models, args.backend))
            else:
                if args.live_test < 1:
                    raise ValueError("Specify a positive duration")
                cfg = settings(dict(backend=args.backend, camera=args.camera, port=args.port))
                result = live(
                    args.models, cfg, threading.Event(), threading.Event(), report, args.live_test
                )
        else:
            from bridge.ui import App

            App(args.models).mainloop()
            return 0
    except Exception as exc:
        result = {"error": str(exc)}
        if not sys.stdout and not args.report:
            from tkinter import messagebox

            messagebox.showerror("GNM VRM Bridge", str(exc))
    output = json.dumps(result, indent=2)
    report(output)
    if args.report:
        args.report.write_text(output + "\n", encoding="utf-8")
    return int("error" in result)


if __name__ == "__main__":
    sys.exit(main())
