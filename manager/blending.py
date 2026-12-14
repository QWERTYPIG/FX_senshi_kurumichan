"""Equal-weight voting over the project's four trained models."""
import csv
from pathlib import Path

BLEND_NAME = 'uniform_blending'
BLEND_MEMBERS = ('ADAboost', 'gru_sequence', 'lightgbm_baseline', 'logistic_regression')
DEFAULT_TIE_BREAK_MODEL = 'lightgbm_baseline'


def blend_predictions(spec, template_path, output_path):
    from script.submit import parse_csv

    if set(spec['members']) != set(BLEND_MEMBERS):
        raise ValueError('Uniform blending requires exactly the four configured models')
    tie_model = spec['tieBreakModel']
    if tie_model not in BLEND_MEMBERS:
        raise ValueError('Tie-break model must be one of the four voting models')
    template = parse_csv(Path(template_path))
    payloads = {}
    for name in BLEND_MEMBERS:
        payload = parse_csv(Path(spec['members'][name]['path']))
        if payload['stockIds'] != template['stockIds'] or payload['dates'] != template['dates']:
            raise ValueError(f'{name}: stock order and dates must match the current template')
        if any(value is None for row in payload['predictions'] for value in row):
            raise ValueError(f'{name}: predictions contain missing values')
        payloads[name] = payload
    output_path = Path(output_path)
    ties = 0
    with output_path.open('w', encoding='utf-8', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(['id', *template['dates']])
        for row_index, stock in enumerate(template['stockIds']):
            predictions = []
            for col in range(len(template['dates'])):
                votes = sum(payloads[name]['predictions'][row_index][col] for name in BLEND_MEMBERS)
                if votes == 2:
                    prediction = payloads[tie_model]['predictions'][row_index][col]
                    ties += 1
                else:
                    prediction = int(votes > 2)
                predictions.append(prediction)
            writer.writerow([stock, *predictions])
    return ties
