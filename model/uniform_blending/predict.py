"""Compose archived manager predictions with an explicit tie-break policy."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ.get('MANAGER_ROOT', Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'script'))
from manager.blending import blend_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=os.environ.get('MANAGER_BLEND_INPUTS'))
    parser.add_argument('--template', type=Path, default=os.environ.get('MANAGER_TEMPLATE'))
    parser.add_argument('--output', type=Path, default=os.environ.get('MANAGER_OUTPUT', 'prediction.csv'))
    args = parser.parse_args()
    if args.inputs is None or args.template is None:
        parser.error('Run from manager or provide --inputs and --template')
    spec = json.loads(args.inputs.read_text(encoding='utf-8'))
    ties = blend_predictions(spec, args.template, args.output)
    print(f'Wrote {args.output}; tie-break model={spec["tieBreakModel"]}, tied cells={ties}')


if __name__ == '__main__':
    main()
