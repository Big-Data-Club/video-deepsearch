"""Launch the migrated scripts without changing their processing logic."""

import argparse
import runpy
import sys


MODULES = {
    "local": "video_search.legacy_pipeline",
    "ocr-api": "video_search.ocr.api_vlm",
    "asr": "video_search.asr.whisper",
    "fuse": "video_search.segmentation.scene_fusion",
    "index": "video_search.retrieval.indexer",
    "search": "video_search.retrieval.searcher",
}


def main():
    parser = argparse.ArgumentParser(description="Run a migrated video processing step.")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in MODULES:
        # These original scripts have no argument parser of their own.
        script_without_args = command in ("asr", "index")
        command_parser = commands.add_parser(command, add_help=script_without_args)
        if not script_without_args:
            command_parser.add_argument("arguments", nargs=argparse.REMAINDER)

    args, remaining = parser.parse_known_args()
    if remaining and args.command in ("asr", "index"):
        parser.error(f"{args.command} does not accept arguments")
    module = MODULES[args.command]
    arguments = remaining + getattr(args, "arguments", [])
    previous_argv = sys.argv
    try:
        sys.argv = [module, *arguments]
        runpy.run_module(module, run_name="__main__")
    finally:
        sys.argv = previous_argv


if __name__ == "__main__":
    main()
