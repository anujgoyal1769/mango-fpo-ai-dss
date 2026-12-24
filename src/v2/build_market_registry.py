"""Create a separate V2 lookup table and review queue. Never merge locations."""
import csv
import json
import hashlib
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict

def read(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))

def write(path, header, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)

def clean(text):
    return ' '.join(text.split())

def location(period, state, district, market):
    state = clean(state)
    aliases = {'Keralam':'Kerala', 'Chattisgarh':'Chhattisgarh', 'NCT of Delhi':'Delhi (NCT)'}
    return period, aliases.get(state,state), clean(district), clean(market)

def local_key(loc):
    return 'local_' + hashlib.sha256(json.dumps(loc).encode()).hexdigest()[:16]

def main():
    root = Path('reports/v2')
    audits = sorted((root/'source_audit').glob('*/raw_labels.csv'))
    if not audits:
        raise SystemExit('Run python3 src/v2/audit_market_sources.py first.')
    folder = audits[-1].parent
    print('Reading', folder)
    log = read(folder/'file_log.csv')
    labels = read(folder/'raw_labels.csv')
    review = read(folder/'market_review.csv')
    periods = {'historical','current'}
    if ({r['period'] for r in log} != periods or any(r['result']!='Read' for r in log)
        or {r['period'] for r in labels} != periods or any(r['label_status']!='Found' for r in labels)):
        raise SystemExit('Incomplete source audit. Check file_log.csv and raw_labels.csv.')
    counts = Counter()
    lookup = []
    for r in labels:
        raw = tuple(r[c] for c in ('period','state','district','market'))
        loc = location(*raw)
        counts[loc] += int(r['processed_rows'])
        lookup.append((*raw, r['variety'], local_key(loc), *loc[1:], r['processed_rows']))
    if len(set(map(local_key, counts))) != len(counts):
        raise SystemExit('Local key collision. No output created.')
    pairs = defaultdict(list)
    for r in review:
        a,b = [location(p,r['state'],r[p+'_district'],r[p+'_market']) for p in ('historical','current')]
        if a not in counts or b not in counts:
            raise SystemExit('Review file and labels disagree. Check the audit folder.')
        pairs[a,b].append(r)
    queue = []
    for (a,b), rows in sorted(pairs.items()):
        reasons = {r['review_reason'] for r in rows}
        blocked = a[2]!=b[2] or 'Ambiguous key' in reasons
        shared = sorted({r['shared_variety'] for r in rows if r['review_reason']=='Named variety and common grade label'})
        queue.append(('Blocked' if blocked else 'Unverified',a[1],a[2],a[3],b[2],b[3],
                      local_key(a),local_key(b),' | '.join(shared),' | '.join(sorted(reasons)),'',''))
    out = root/'market_registry'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    write(out/'market_lookup.csv',['period','raw_state','raw_district','raw_market','raw_variety',
        'local_key','state','district','market','records'],lookup)
    write(out/'review_queue.csv',['status','state','historical_district','historical_market',
          'current_district','current_market','historical_key','current_key','named_varieties_with_common_grade',
          'review_reasons','official_reference','review_notes'],queue)
    print('Processed rows represented:',sum(counts.values()))
    print('Source-specific locations:',len(counts))
    print('Pairs for review:',len(queue),'including blocked:',sum(row[0]=='Blocked' for row in queue))
    print('Merged locations: 0. Local keys are not government IDs.')
    print('Saved in',out)

if __name__ == '__main__':
    main()
