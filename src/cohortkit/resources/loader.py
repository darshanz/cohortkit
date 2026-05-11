import json
from importlib import resources
from typing import Any, Dict, Optional


def load_json(package: str, filename: str, default: Any) -> Any:
    try:
        with resources.open_text(package, filename, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, ModuleNotFoundError, json.JSONDecodeError):
        return default


def load_dictionary(filename: str, default: Optional[Dict] = None) -> Dict:
    return load_json(
        "cohortkit.resources.dictionaries",
        filename,
        default or {},
    )


def load_resource(filename: str, default: Any) -> Any:
    return load_json("cohortkit.resources", filename, default)
