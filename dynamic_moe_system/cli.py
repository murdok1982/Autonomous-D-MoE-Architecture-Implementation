"""D-MoE 3.0 command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import sys

from dynamic_moe_system.config import ConfigError, MoESystemConfig


def _config_check(args: argparse.Namespace) -> int:
    try:
        config = MoESystemConfig.load_json(args.path)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(config.to_dict(), indent=2))
    return 0


def _sbom(args: argparse.Namespace) -> int:
    from dynamic_moe_system.security.scanner import generate_sbom, scan_secrets

    sbom = generate_sbom(args.output)
    findings = scan_secrets(args.root)
    print(json.dumps({"components": len(sbom["components"]), "secret_findings": [f.to_dict() for f in findings]}, indent=2))
    return 1 if findings else 0


def _smoke(args: argparse.Namespace) -> int:
    from dynamic_moe_system.distributed.smoke import run

    summary = run(args.world_size, args.output)
    print(json.dumps(summary, indent=2))
    return 0 if summary["ok"] else 1


def _dashboard(args: argparse.Namespace) -> int:
    from dynamic_moe_system.dashboard import serve_snapshot_file

    if not os.path.exists(args.snapshot):
        print(f"Snapshot not found: {args.snapshot}", file=sys.stderr)
        return 2
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not args.allow_remote:
        print("Refusing non-loopback bind without --allow-remote", file=sys.stderr)
        return 2
    serve_snapshot_file(args.snapshot, host=args.host, port=args.port, allow_non_loopback=args.allow_remote)
    return 0


def _capabilities(_args: argparse.Namespace) -> int:
    from dynamic_moe_system.model_integration import list_capabilities

    print(json.dumps([capability.to_dict() for capability in list_capabilities()], indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dmoe", description="D-MoE 3.0 utilities")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("config-check", help="validate and migrate a JSON configuration")
    check.add_argument("path")
    check.set_defaults(func=_config_check)

    sbom = sub.add_parser("sbom", help="generate a CycloneDX-style SBOM and scan secrets")
    sbom.add_argument("--output", default="artifacts/sbom.json")
    sbom.add_argument("--root", default=".")
    sbom.set_defaults(func=_sbom)

    smoke = sub.add_parser("distributed-smoke", help="run a real 2-process gloo smoke test")
    smoke.add_argument("--world-size", type=int, default=2)
    smoke.add_argument("--output", default=None)
    smoke.set_defaults(func=_smoke)

    dashboard = sub.add_parser("dashboard", help="serve the read-only dashboard from a snapshot")
    dashboard.add_argument("--snapshot", default="./logs/system_snapshot.json")
    dashboard.add_argument("--host", default="127.0.0.1")
    dashboard.add_argument("--port", type=int, default=8765)
    dashboard.add_argument("--allow-remote", action="store_true", help="explicitly allow a non-loopback bind (no auth)")
    dashboard.set_defaults(func=_dashboard)

    capabilities = sub.add_parser("capabilities", help="list declared model adapters")
    capabilities.set_defaults(func=_capabilities)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
