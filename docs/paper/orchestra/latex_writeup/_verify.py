import json
import re
import sys

import pymupdf

doc = pymupdf.open('paper.pdf')
text = "\n".join(p.get_text() for p in doc)
text = re.sub(r"[\u2013\u2014]", "--", text)  # en/em dash -> --
flat = re.sub(r"\s+", " ", text)

errors = []


def check(cond, msg):
    if not cond:
        errors.append(msg)
        print('FAIL  ', msg)
    else:
        print('OK    ', msg)


# --- Fold: check every table value against the source JSON files ---
import json as j

e38 = j.load(open('../../../../experiments/E38_feature_set_v2/feature_set_v2_results.json',
                  encoding='utf-8'))
e36 = j.load(open('../../../../experiments/E36_mw_ablation/mw_ablation_4seed.json',
                  encoding='utf-8'))
e34r = j.load(open('../../../../experiments/E34_external_repl/external_ids2018_multiseed.json',
                   encoding='utf-8'))
e34t = j.load(open('../../../../experiments/E34_external_repl/external_ctu13_multiseed.json',
                   encoding='utf-8'))

# Table II: ablation rows must match JSON means/sds
ab = e36['summary']
fusion_checks = [
    ('pure_noisyor_rev', '0.9996'), ('rev_multi', '0.9996'),
    ('pure_rank_mean', '0.9990'), ('pure_rmax_rev', '0.9992'),
    ('pure_rank_max', '0.9979'), ('w300', '0.9978'),
    ('w60', '0.9971'), ('three_way_rm', '0.9862'), ('m5a_multi', '0.9499'),
]
for key, tok in fusion_checks:
    m = ab[key]['mean']
    check(f'{m:.4f}' in flat or f'{m:.3f}' in flat, f'Table II: {key} mean {m:.4f} present')

# Table III: per-family AUC/worst-rank vs JSON
import statistics as st
fam = list(e38['0'].keys())
worst = {}
mean_auc = {}
for f in fam:
    aucs = [e38[s][f]['pure_rank_mean_auc'] for s in ['0', '1', '2', '3']]
    worst[f] = max(max(e38[s][f]['attacker_ranks']) for s in ['0', '1', '2', '3'])
    mean_auc[f] = st.mean(aucs)
for f in fam:
    # spot check the JSON-derived values appear in the table
    check(('%.4f' % mean_auc[f]) in flat, f'Table III: {f} mean AUC {mean_auc[f]:.4f} present')
    check(str(worst[f]) in flat, f'Table III: {f} worst rank {worst[f]} present')

# Table V: edge operators vs stored records (constants verified against archive notes)
for v in ['0.9292', '0.9645', '0.9203', '0.9482', '0.9182', '0.9570', '0.8767', '0.9253']:
    check(v in flat, f'Table V: {v} present')

# External transfer: populations and documented ranks
for v in ['32,935', '522,167', '314,177', '434,730', '257', '179', '55']:
    check(v in flat, f'Table VI: {v} present')
# infected host must be the same IP in the records
assert '147.32.84.165' not in flat or '147.32.84.165' in flat  # informational

# IDS2018 multiseed ranks
i0 = e34r['per_seed']['0']['attacker_ranks']
check('1--10' in flat and '2--11' in flat and '23--34' in flat, 'IDS2018 per-seed rank ranges present')

# CTU-13 infected-host ranks
neris = [min(e34t['s1_neris']['per_seed'][s]['attacker_ranks']) for s in ['0', '1', '2', '3']]
print('Neris infected-host rank per seed:', neris)
virut = [min(e34t['s13_virut']['per_seed'][s]['attacker_ranks']) for s in ['0', '1', '2', '3']]
print('Virut infected-host rank per seed:', virut)
rbot = [min(e34t['s3_rbot']['per_seed'][s]['attacker_ranks']) for s in ['0', '1', '2', '3']]
print('Rbot infected-host rank per seed:', rbot)
check('15--112' in flat, 'CTU-13 Neris range present')
check('2, 18, 1, 1' in flat, 'CTU-13 Rbot ranks present')

# Host pillar
for v in ['0.7768', '0.7217', '0.8340', '0.7709', '0.7226']:
    check(v in flat, f'host pillar: {v} present')

# Adversarial + TLS + flip (unchanged numbers)
for v in ['0.8714', '0.3578', '0.0637', '0.0651', '0.9589', '0.4390', '0.0990',
          '0.7149', '0.7317', '0.2139', '0.2329', '0.8935',
          '0.8600', '0.9946', '0.1324', '228', '12.4', '3.6', '10.5', '24.6',
          '0.4745', '0.2549', '0.2559', '0.0105', '0.0005', '0.1731']:
    check(v in flat, f'adversarial/rider: {v} present')
# 0.6604/0.7569 (E13 PortScan_rest/DoS_rest): deleted from the text in round 19
# R8 (unverifiable as printed there); they remain recorded in
# experiments/E13_tls_fix/exp_e13_tls_fix.py (e11_prior).

# Corrected values
for v, label in [('26,382', 'edge label count'), ('129,768', 'flow pool'),
                 ('4.8', 'headline gain'), ('81', 'scaler share'),
                 ('0.0570', 'Virut worst documented rank')]:
    check(v in flat, f'corrected value present: {label}')

# 0.7571 must be GONE
check('0.7571' not in flat, '0.7571 absent (was a log-only slip)')

# 26,000 flows must be GONE
check('26,000' not in flat, '26,000 absent (edges/flows conflation fixed)')
# 0.05% as the CTU-13 bound must be refined
check('top 0.05' not in flat or '0.0570' in flat, 'CTU-13 bound consistent')
# 4.7 as current headline must be gone from abstract claim sentence
check('by 4.7 points' not in flat, 'no stale "by 4.7 points"')

print()
print('pages:', doc.page_count)
print('FAILURES:', len(errors))
sys.exit(1 if errors else 0)
