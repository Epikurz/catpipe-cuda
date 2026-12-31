"""Select a resident calculator without loading the native core at startup."""
from pathlib import Path

HPNN_BACKENDS = ("hpnn", "hpnn2")
BACKENDS = ("auto", *HPNN_BACKENDS, "dpa3", "turbomace", "eqv2")


def resolve_backend(model, backend="auto"):
    if backend not in BACKENDS:
        raise ValueError(f"Unknown calculator backend {backend!r}")
    suffix = Path(model).suffix.lower()
    if backend in ("eqv2", "dpa3"):
        if suffix != ".pt":
            raise ValueError(f"Use a .pt checkpoint for {backend}")
        return backend
    if suffix == ".model":
        raise ValueError("Convert a trusted MACE checkpoint first: turbomace-export input.model -o input.tmace")
    if backend == "hpnn2":
        if suffix != ".pth":
            raise ValueError("hpnn2 requires a compatible .pth model")
        return backend
    detected = "turbomace" if suffix == ".tmace" else "hpnn"
    if backend not in ("auto", detected):
        raise ValueError(f"Model {model} does not match backend {backend}; use .tmace for TurboMACE")
    return detected


def validate_stage(backend, stage):
    if stage not in (None, "prepare", "filter", "search", "analyze"):
        raise ValueError(f"Unknown {backend} stage {stage}")


def create_engine(model, *, backend="auto", device="cuda:0", batch_size=8, d3=False,
                  stage=None, **options):
    """Return a calculator with calculate, calculate_batch and fixed-cell optimize."""
    kind = resolve_backend(model, backend)
    validate_stage(kind, stage)
    if kind == "turbomace" and stage == "search" and not str(device).startswith("cuda"):
        raise ValueError("TurboMACE TS search requires CUDA")
    if kind == "dpa3":
        from .dpa3 import DPA3Engine
        return DPA3Engine(model, device=device, batch_size=batch_size, d3=d3, **options)
    if kind == "eqv2":
        from .eqv2 import EqV2Engine
        return EqV2Engine(model, device=device, batch_size=batch_size, d3=d3, **options)
    if kind in HPNN_BACKENDS:
        if options.get("d3_backend") == "auto":
            options.pop("d3_backend")
        if options.get("d3_backend") == "turbomace":
            raise ValueError("Use CC-D3 fast or reference in this distribution")
        from .engine import Engine
        from .hpnn2 import HPNN2Engine
        cls = HPNN2Engine if kind == "hpnn2" else Engine
        return cls(model, device=device, batch_size=batch_size, d3=d3, **options)
    from .turbo import TurboEngine
    return TurboEngine(model, device=device, batch_size=batch_size, d3=d3, **options)


def add_d3_backend(parser):
    parser.add_argument("--d3-backend", choices=("auto", "fast", "reference"), default="auto")


def add_backend_args(parser):
    add_d3_backend(parser)
    parser.add_argument("--backend", choices=BACKENDS, default="auto",
                        help="auto selects hpnn for .pth and turbomace for .tmace. Select hpnn2 for CUDA spline or eqv2 or dpa3 for .pt")


def cli_engine(args, parser, *, search=False):
    try:
        kind = resolve_backend(args.model, args.backend)
        options = dict(harmonics=args.harmonics, radial=args.radial, message=args.message,
                       d3_backend=args.d3_backend)
        if hasattr(args, "d3_xc"):
            options.update(d3_xc=args.d3_xc, d3_damping=args.d3_damping)
        if hasattr(args, "skin"):
            options.update(skin=args.skin, cuda_graph=not args.no_graph)
        if kind in ("eqv2", "turbomace", "dpa3"):
            tuning = ("harmonics", "radial", "message")
            if any(options[k] != parser.get_default(k) for k in tuning) or getattr(args, "no_graph", False):
                parser.error("HPNN tuning flags are not supported for this backend")
            options = {k: v for k, v in options.items() if k in ("skin", "d3_xc", "d3_damping", "d3_backend")}
        size = getattr(args, "batch_size", 8)
        if search and kind in HPNN_BACKENDS and size == "auto":
            size = 8
        return create_engine(args.model, backend=kind, device=args.device,
                             batch_size=size, d3=args.d3, **options)
    except (ImportError, ValueError) as exc:
        parser.error(str(exc))
