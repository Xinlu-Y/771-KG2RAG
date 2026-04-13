"""
Evaluate all experiment results and print a formatted table.
Usage: cd code && python eval_all.py
"""
import os
import ujson as json
from util.hotpot_evaluate_v1 import update_answer, update_sp

def evaluate(pred_path, gold_data):
    with open(pred_path) as f:
        prediction = json.load(f)

    metrics = {'em': 0, 'f1': 0, 'prec': 0, 'recall': 0,
               'sp_em': 0, 'sp_f1': 0, 'sp_prec': 0, 'sp_recall': 0,
               'joint_em': 0, 'joint_f1': 0, 'joint_prec': 0, 'joint_recall': 0}
    count = 0
    for dp in gold_data:
        cur_id = dp['_id']
        if cur_id not in prediction['answer']:
            continue
        em, prec, recall = update_answer(metrics, prediction['answer'][cur_id], dp['answer'])
        if cur_id not in prediction['sp']:
            continue
        sp_em, sp_prec, sp_recall = update_sp(metrics, prediction['sp'][cur_id], dp['supporting_facts'])
        count += 1

        joint_prec = prec * sp_prec
        joint_recall = recall * sp_recall
        joint_f1 = 2 * joint_prec * joint_recall / (joint_prec + joint_recall) if (joint_prec + joint_recall) > 0 else 0.0
        joint_em = em * sp_em
        metrics['joint_em'] += joint_em
        metrics['joint_f1'] += joint_f1
        metrics['joint_prec'] += joint_prec
        metrics['joint_recall'] += joint_recall

    for k in metrics:
        metrics[k] = metrics[k] / count * 100 if count > 0 else 0.0
    metrics['count'] = count
    return metrics


def print_table(title, result_files, output_dir, gold_all):
    """Print a formatted evaluation table for a group of result files."""
    if not result_files:
        return
    print(f'\n{"=" * 120}')
    print(f'  {title}')
    print('=' * 120)
    header = (f'{"Method":<40} {"Ans F1":>7} {"Ans P":>7} {"Ans R":>7}'
              f' {"SP F1":>7} {"SP P":>7} {"SP R":>7}'
              f' {"Jnt F1":>7} {"Jnt P":>7} {"Jnt R":>7}')
    print(header)
    print('-' * 120)

    for fname in result_files:
        pred_path = os.path.join(output_dir, fname)
        parts = fname.replace('.json', '').split('_')
        n_part = [p for p in parts if p.startswith('n') and p[1:].isdigit()]
        n = int(n_part[0][1:]) if n_part else 0
        gold_data = gold_all[:n] if n > 0 else gold_all

        m = evaluate(pred_path, gold_data)
        label = fname.replace('.json', '')
        print(f'{label:<40} {m["f1"]:>7.2f} {m["prec"]:>7.2f} {m["recall"]:>7.2f}'
              f' {m["sp_f1"]:>7.2f} {m["sp_prec"]:>7.2f} {m["sp_recall"]:>7.2f}'
              f' {m["joint_f1"]:>7.2f} {m["joint_prec"]:>7.2f} {m["joint_recall"]:>7.2f}')

    print('=' * 120)


def main():
    gold_path = '../data/hotpotqa/hotpot_dev_distractor_v1.json'
    with open(gold_path) as f:
        gold_all = json.load(f)

    output_dir = '../output/hotpot'
    all_files = sorted([f for f in os.listdir(output_dir) if f.endswith('.json') and '_n' in f])

    if not all_files:
        print('No result files found in ../output/hotpot/')
        return

    distractor_files = [f for f in all_files if f.startswith('distractor_') and 'no_norm' not in f]
    fullwiki_files = [f for f in all_files if f.startswith('fullwiki_') and 'no_norm' not in f]
    norm_files = [f for f in all_files if 'no_norm' in f]
    other_files = [f for f in all_files if f not in distractor_files + fullwiki_files + norm_files]

    print_table('DISTRACTOR SETTING', distractor_files, output_dir, gold_all)
    print_table('FULLWIKI SETTING', fullwiki_files, output_dir, gold_all)
    print_table('ENTITY NORMALIZATION ABLATION', norm_files, output_dir, gold_all)
    print_table('OTHER', other_files, output_dir, gold_all)


if __name__ == '__main__':
    main()
