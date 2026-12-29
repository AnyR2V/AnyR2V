"""Download the pinned upstream video tokenizer and text encoder."""

from cosmos_transfer2._src.imaginaire.utils.checkpoint_db import get_checkpoint_by_uuid

COMPONENTS = {
    "Wan video tokenizer": "685afcaa-4de2-42fe-b7b9-69f7a2dee4d8",
    "Text encoder and tokenizer": "cb3e3ffa-7b08-4c34-822d-61c7aa31a14f",
}


def main():
    for name, identifier in COMPONENTS.items():
        print(f"Preparing {name} ...", flush=True)
        path = get_checkpoint_by_uuid(identifier).path
        print(f"Ready: {path}", flush=True)


if __name__ == "__main__":
    main()
