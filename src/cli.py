import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

from src.ingestion import ingest_node_input
from src.nim_advisor import request_nim_advisory
from src.reconciler import reconcile_states


def _load_json_input(raw: str) -> Dict[str, Any]:
    path = Path(raw)
    if path.exists() and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads(raw)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare any Node A and Node B JSON states with UESP/PRCE diagnostics and optional NVIDIA NIM review."
    )
    parser.add_argument("--node-a", required=True, help="Path to Node A JSON file or inline JSON string.")
    parser.add_argument("--node-b", required=True, help="Path to Node B JSON file or inline JSON string.")
    parser.add_argument("--label-a", default="Node A", help="Display label for Node A.")
    parser.add_argument("--label-b", default="Node B", help="Display label for Node B.")
    parser.add_argument("--context", default="General state reconciliation", help="Domain context for the NIM advisor.")
    parser.add_argument("--strategy", choices=["prefer_a", "prefer_b", "manual"], default="prefer_b")
    parser.add_argument("--session-id", default="UESP_CLI_001")
    parser.add_argument("--advise", action="store_true", help="Call NVIDIA NIM Microservices for a PhD-level review.")
    args = parser.parse_args()

    node_a, summary_a = ingest_node_input(args.node_a)
    node_b, summary_b = ingest_node_input(args.node_b)

    report = reconcile_states(
        node_a=node_a,
        node_b=node_b,
        strategy=args.strategy,
        session_id=args.session_id,
    )

    output: Dict[str, Any] = {"diagnostic": asdict(report)}
    if args.advise:
        output["nim_advisory"] = request_nim_advisory(
            report=report,
            node_a_label=args.label_a,
            node_b_label=args.label_b,
            domain_context=args.context,
        )

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
