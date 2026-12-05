"""Convert explicitly selected local weights into a NInfer v3 artifact."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import sys
from collections.abc import Mapping

from .official_recipes import RECIPES
from .pipeline import convert
from .proposal import DEFAULT_RANKING, add_official_proposal
from .inkling2 import build_model as build_inkling2
from .qwen3_5 import build_model as build_qwen3_5
from .qwen4_exp import build_model as build_qwen4_exp
from .recipe import Recipe
from .sources.gguf import GGUFSource
from .sources.inkling2_drafter import open_drafter
from .sources.inkling2_pack import Inkling2Pack, TIERS
from .sources.safetensors import SafetensorsSource


class SourceInputs(Mapping):
    """Named optional sources are opened only when a recipe or component requests one."""

    def __init__(self, base, paths, stack):
        self._sources = {"base": base}
        self._paths = dict(paths)
        self._stack = stack

    def __getitem__(self, name):
        if name not in self._sources:
            if name not in self._paths:
                raise ValueError(
                    f"selected recipe requires source {name!r}; provide --source {name}=PATH"
                )
            self._sources[name] = self._stack.enter_context(
                SafetensorsSource(self._paths[name])
            )
        return self._sources[name]

    def __iter__(self):
        return iter(dict.fromkeys((*self._sources, *self._paths)))

    def __len__(self):
        return len(set(self._sources) | set(self._paths))

    def provenance(self):
        result = {}
        for name, source in self._sources.items():
            record = {"path": str(source.path)}
            manifest = source.root / "source-manifest.json"
            if manifest.is_file():
                data = json.loads(manifest.read_text())
                record.update(
                    {
                        key: data[key]
                        for key in ("repository", "revision")
                        if key in data
                    }
                )
            result[name] = record
        return result


def _pairs(values, label):
    result = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in result:
            raise ValueError(f"{label} requires unique NAME=PATH entries")
        result[name] = Path(path)
    return result


def _function(value: str):
    if value in RECIPES:
        return RECIPES[value]
    filename, separator, function = value.rpartition(":")
    if not separator or "/" in function or "\\" in function:  # no ":FUNCTION", or a drive letter
        filename, function = value, "configure"
    path = Path(filename).resolve()
    spec = importlib.util.spec_from_file_location("ninfer_user_recipe", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load recipe file {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    result = getattr(module, function)
    if not callable(result):
        raise TypeError(f"{value}: recipe entry must be callable")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="primary checkpoint/config and default resources",
    )
    parser.add_argument(
        "--recipe",
        required=True,
        help="official name or Python file[:function]; defaults to configure in a file",
    )
    parser.add_argument(
        "--override",
        help="Python configuration applied after the selected recipe and proposal",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="named source such as quantized, dflash or dflash2 (Inkling-2 dspark: the "
        "release's mtp.safetensors or a llama.cpp dflash .gguf)",
    )
    parser.add_argument(
        "--components",
        default="text",
        help="comma-separated text,vision,mtp,dflash,dflash2 (Inkling-2: text,vision,dspark)",
    )
    parser.add_argument(
        "--resource",
        action="append",
        default=[],
        metavar="ROLE=PATH",
        help="override a final frontend resource",
    )
    parser.add_argument(
        "--proposal",
        action="store_true",
        help="include the existing indexed proposal head",
    )
    parser.add_argument(
        "--tier",
        action="append",
        default=[],
        metavar="ROLE=TYPE",
        help="official Inkling-2 pack tier override; roles and allowed types: "
        + "; ".join(f"{role}: {'/'.join(allowed)} (default {default})" for role, (default, allowed) in TIERS.items())
        + "; drafter: the DSpark drafter's matrices from mtp.safetensors, any block type (default q8_0)",
    )
    parser.add_argument("--proposal-rows", type=int, default=131072)
    parser.add_argument("--ranking", type=Path, default=DEFAULT_RANKING)
    parser.add_argument("--name", help="public instance name saved in metadata")
    parser.add_argument(
        "--resources",
        type=Path,
        help="frontend resource directory (required when --model is a .gguf file)",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows-per-chunk", type=int, default=512)
    parser.add_argument("--max-file-bytes", type=int, default=32_000_000_000)
    args = parser.parse_args(argv)
    components = tuple(args.components.split(","))
    if len(components) != len(set(components)):
        raise ValueError("components must not repeat")
    paths = _pairs(args.source, "source")
    if "base" in paths:
        raise ValueError("select the base source with --model")
    overrides = _pairs(args.resource, "resource")
    tiers = {}
    for value in args.tier:
        role, separator, kind = value.partition("=")
        if not separator or not role or not kind or role in tiers:
            raise ValueError("--tier requires unique ROLE=TYPE entries")
        tiers[role] = kind
    with ExitStack() as stack:
        config = args.model / "config.json"
        pack = config.is_file() and json.loads(config.read_text()).get("model_type") == "inkling2_loop"
        if args.model.suffix == ".gguf" or pack:
            resources = args.resources or (args.model if pack else None)
            if resources is None:
                raise ValueError("a .gguf model requires --resources")
            if args.proposal:
                raise ValueError("the Inkling-2 path has no indexed proposal head")
            drafter_tier = tiers.pop("drafter", "q8_0")
            if tiers and not pack:
                raise ValueError("--tier applies to the official Inkling-2 pack only")
            if set(components) - {"text", "vision", "dspark"}:
                raise ValueError("the Inkling-2 path has the components text, vision and dspark")
            if "vision" in components and not pack:
                raise ValueError("--components vision requires the official Inkling-2 checkpoint")
            if "dspark" in components and "dspark" not in paths:
                raise ValueError("--components dspark requires --source dspark=PATH")
            if "dspark" in paths and "dspark" not in components:
                raise ValueError("--source dspark=PATH requires --components text,dspark")
            base = stack.enter_context(
                Inkling2Pack(args.model, tiers) if pack else GGUFSource(args.model)
            )
            drafter = (
                stack.enter_context(open_drafter(paths["dspark"], drafter_tier))
                if "dspark" in components
                else None
            )
            model = build_inkling2(
                base,
                resource_dir=resources,
                resource_overrides=overrides,
                drafter=drafter,
                vision="vision" in components,
            )
            sources = {"tiers": base.tiers} if pack else {}
            recipe = Recipe(model)
            _function(args.recipe)(model, recipe, sources)
            if args.override:
                _function(args.override)(model, recipe, sources)
            base_provenance = {"base": {"path": str(args.model)}}
            if drafter is not None:
                base_provenance["dspark"] = {"path": str(paths["dspark"])}
                if not str(paths["dspark"]).endswith(".gguf"):
                    base_provenance["dspark"]["tier"] = drafter_tier
        else:
            base = stack.enter_context(SafetensorsSource(args.model))
            sources = SourceInputs(base, paths, stack)
            companions = {
                key: sources[key] for key in ("dflash", "dflash2") if key in components
            }
            architectures = base.config.get("architectures", [])
            qwen4_exp = architectures in (
                ["Qwen4ExpForConditionalGeneration"],
                ["Qwen4ExpForCausalLM"],
            )
            if qwen4_exp and args.proposal:
                raise ValueError("Qwen4Exp does not have an indexed proposal head")
            build_model = build_qwen4_exp if qwen4_exp else build_qwen3_5
            model = build_model(
                base,
                components=components,
                companions=companions,
                resource_overrides=overrides,
            )
            recipe = Recipe(model)
            _function(args.recipe)(model, recipe, sources)
            if args.proposal:
                add_official_proposal(
                    recipe, ranking=args.ranking, rows=args.proposal_rows
                )
            if args.override:
                _function(args.override)(model, recipe, sources)
            base_provenance = sources.provenance()

        def progress(index, total, job):
            label = job.parameters[0]
            if len(job.parameters) > 1:
                label += f" (+{len(job.parameters)-1})"
            print(
                f"[{index+1}/{total}] {label}: {job.spec.format} {job.spec.shape}",
                flush=True,
            )

        provenance = {
            "converter": "ninfer-v3",
            "recipe": args.recipe,
            "sources": base_provenance,
        }
        if args.override:
            provenance["override"] = args.override
        if args.proposal:
            provenance["ranking"] = str(args.ranking)
        report = convert(
            model,
            recipe,
            args.out,
            name=args.name,
            provenance=provenance,
            device=args.device,
            rows_per_chunk=args.rows_per_chunk,
            max_file_bytes=args.max_file_bytes,
            progress=progress,
        )
        print(
            f"wrote {args.out}: {report['objects']} objects, {len(report['files'])} files, {report['seconds']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
