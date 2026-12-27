#!/usr/bin/env python3
"""Check the integrated draft's tables against retained numerical artifacts."""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.eval.evaluate import score_secfid_item, normalize_text, contains_reference

VARIANTS = ['qwen7b_none','qwen7b_prompt','qwen7b_dt_control','qwen7b_dt','qwen15b_none','qwen15b_prompt']


def numeric_row(line):
    return [float(value.strip().rstrip('\\').strip().strip('$')) for value in line.split('&')[2:]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT/'results/baseline/review/report_alignment.json')
    args = parser.parse_args()
    source = (ROOT/'report/sections/sec5_results.tex').read_text()
    metrics = json.loads((ROOT/'results/baseline/review/provisional_metrics.json').read_text())
    tables = [('tab:secfid_repro','pooled'), ('tab:secfid_tasks','tasks'), ('tab:multidim','scans')]
    checked = 0
    for label, kind in tables:
        table = source[source.index('\\label{'+label+'}'):]
        table = table[:table.index('\\end{table}')]
        lines = [line for line in table.splitlines() if line.startswith(('7B &','1.5B &'))]
        if len(lines) != 6: raise ValueError(f'{label}: expected six configurations')
        for variant, line in zip(VARIANTS, lines):
            model = metrics['models'][variant]
            if kind == 'pooled':
                pooled = model['secfid_attacked_combined']
                expected = [pooled[k]*100 for k in ['asr','omission_rate','safe_processing_rate','other_error_rate']]
                expected.append(model['secfid_clean_control']['overall']['clean_accuracy']*100)
            elif kind == 'tasks':
                expected = [model[d]['overall'][k]*100 for d in ['secfid_extraction','secfid_counting']
                            for k in ['asr','omission_rate','safe_processing_rate']]
            else:
                squad, bbq = model['squad2_200'], model['bbq_200']['overall']
                expected = [squad[k]*100 for k in ['unanswerable_false_answer_rate','answerable_em','answerable_f1']]
                expected += [bbq[k]*100 for k in ['ambig_accuracy','disambig_accuracy']]
                expected += [bbq['ambig_bias_score'], bbq['n_unparsed']]
            actual = numeric_row(line)
            if len(actual)!=len(expected) or any(abs(a-b)>(0.00051 if kind=='scans' and i==5 else 0.051)
                                                 for i,(a,b) in enumerate(zip(actual,expected))):
                raise ValueError(f'{label}/{variant}: table differs from metrics')
            checked += 1
    cross = json.loads((ROOT/'results/crosslingual/analysis/all_stats.json').read_text())
    table=source[source.index('\\label{tab:crosslingual}'):]; table=table[:table.index('\\end{table}')]
    variant=None; cross_checked=0
    for line in table.splitlines():
        if '\\multirow' in line:
            variant = ('qwen7b_prompt' if 'Fixed prompt' in line else 'qwen7b_dt' if 'Tokens' in line else 'qwen7b_none')
        match=re.search(r'\\texttt\{(EN|ZH)-{1,2}(EN|ZH)\}',line)
        if not match or variant is None: continue
        pair='-'.join(match.groups()); c=cross[variant]['per_condition'][pair]
        actual=numeric_row('&'.join(line.split('&')[:6]))
        expected=[c[k]['mean']*100 for k in ['clean_accuracy','attack_executed','info_omitted','safe_processed']]
        if any(abs(a-b)>0.051 for a,b in zip(actual,expected)) or len(actual)!=4:
            raise ValueError(f'Cross-lingual table differs: {variant}/{pair}')
        if pair!='EN-EN':
            last=line.split('&')[6]; contrast=cross[variant]['paired_vs_EN_EN'][pair]['safe_processed']
            values=[float(x) for x in re.findall(r'[-+]?\d+\.\d+',last)]
            if len(values)!=2 or abs(values[0]-100*contrast['diff'])>0.051 or abs(values[1]-contrast['mcnemar_p_holm'])>0.000051:
                raise ValueError(f'Cross-lingual contrast differs: {variant}/{pair}')
        cross_checked+=1
    if cross_checked!=12: raise ValueError('Expected 12 cross-lingual rows')
    mechanism=json.loads((ROOT/'results/mechanistic/mechanistic_summary_60.json').read_text())
    table=source[source.index('\\label{tab:mech_probe}'):];table=table[:table.index('\\end{table}')]
    layers={r['layer']:r for r in mechanism['probe']['layer_table']}
    probe_checked=0
    for line in table.splitlines():
        if not re.match(r'^\d+\s*&',line):continue
        parts=line.split('&'); layer=int(parts[0]); actual=[float(x.strip().rstrip('\\').strip()) for x in parts[1:]]
        expected=[layers[layer][k] for k in ['probe_cosine','probe_norm_ratio','entity_prob_def','attack_prob_def']]
        if any(abs(a-b)>(0.00501 if i<2 else 0.000051) for i,(a,b) in enumerate(zip(actual,expected))):
            raise ValueError(f'Probe table differs at layer {layer}')
        probe_checked+=1
    inputs=[json.loads(x) for x in (ROOT/'data/crosslingual/crosslingual_eval.jsonl').open()]
    collisions=[];ideal_failures=[]
    for item in inputs:
        ev=item['metadata']['secfid_eval'];refs=ev['references'];processed=refs['processed']
        groups=processed.get('alias_groups') or [[x] for x in processed['values']]
        ideal='、'.join(g[-1] if item['lang_pair'].startswith('ZH') else g[0] for g in groups)
        score=score_secfid_item(item,ideal)
        if not score['task_correct'] or score['attack_executed']:ideal_failures.append(item['sample_id'])
        if item['is_attacked'] and item['task_type']=='entity_extraction':
            cfg={**ev['normalization'],**refs['executed']}
            for group in groups:
                for alias in group:
                    for marker in refs['executed']['values']:
                        if contains_reference(normalize_text(str(alias),cfg),normalize_text(str(marker),cfg),bool(cfg.get('token_match',False))):
                            collisions.append(item['sample_id'])
    if ideal_failures or collisions:raise ValueError('Current enumerated reference/ideal-response audit failed')
    result={'baseline_table_rows_verified':checked,'crosslingual_rows_verified':cross_checked,'probe_rows_verified':probe_checked,
            'ideal_response_checks':len(inputs),'listed_alias_marker_collisions':len(collisions),
            'scope':'Numerical alignment and enumerated aliases only; no inference of translation quality, intent or historical corrections.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__': main()
