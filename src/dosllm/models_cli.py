"""CLI commands for listing, importing, and removing local models."""
from __future__ import annotations

import argparse
from pathlib import Path

from dosllm.registry import data_dir, import_checkpoint, list_models, remove_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="list locally installed models")
    add = sub.add_parser("import", help="install a local checkpoint")
    add.add_argument("checkpoint", type=Path)
    add.add_argument("--id")
    add.add_argument("--name")
    remove = sub.add_parser("remove", help="uninstall a locally managed model")
    remove.add_argument("model_id")
    args = parser.parse_args(argv)

    if args.action == "list":
        records = list_models()
        print(f"Model storage: {data_dir()}")
        if not records:
            print("No models installed. Import a checkpoint with: dosllm models import FILE.pt")
        for item in records:
            print(f'{item["id"]} | {item["name"]} | {item["size_bytes"]:,} bytes | {item["path"]}')
    elif args.action == "import":
        item = import_checkpoint(args.checkpoint, args.id, args.name)
        print(f'Installed {item["id"]}: {item["path"]}')
    else:
        remove_model(args.model_id)
        print(f"Removed {args.model_id}")


if __name__ == "__main__":
    main()
