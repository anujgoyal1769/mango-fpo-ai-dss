"""Stage newer OGD records separately. Optional argument: downloaded government CSV."""
import csv, json, sys, getpass, math, re
from pathlib import Path
from datetime import datetime, date, timezone, timedelta
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError, URLError

URL='https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070'
CUTOFF=date(2026,7,29)
IST=timezone(timedelta(hours=5,minutes=30))
FIELDS='date state district market commodity variety grade min_price max_price modal_price'.split()

def api():
    key=getpass.getpass('Enter data.gov.in API key (hidden): ').strip()
    if not key:
        raise ValueError('No API key entered.')
    rows=[]
    for _ in range(100):
        q=urlencode({'api-key':key,'format':'json','filters[commodity]':'Mango','offset':len(rows),'limit':100})
        with urlopen(URL+'?'+q,timeout=120) as response:
            payload=json.load(response)
        batch=payload.get('records')
        if not isinstance(batch,list) or str(payload.get('status','')).lower()=='error':
            raise ValueError('Unexpected API response. Check your access or use the CSV option.')
        if any(normalize(r).get('commodity','').casefold()!='mango' for r in batch):
            raise ValueError('Commodity filter was not exact. Download the government CSV instead.')
        rows.extend(batch)
        if len(rows)>=int(payload['total']):
            return rows
        if not batch:
            break
    raise ValueError('Incomplete pagination. No data saved.')

def normalize(row):
    return {re.sub('[^a-z0-9]','',str(k).lower()):str(v or '').strip() for k,v in row.items()}

def parse_day(s):
    for fmt in ('%d/%m/%Y','%d-%m-%Y','%Y-%m-%d'):
        try:
            return datetime.strptime(s,fmt).date()
        except ValueError:
            pass
    raise ValueError('Unknown date')

def main():
    if len(sys.argv)>1:
        with open(sys.argv[1],encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        source=Path(sys.argv[1]).name
    else:
        rows=api()
        source=URL
    now=datetime.now(IST)
    good=set()
    mango=bad=old=0
    if rows and 'commodity' not in normalize(rows[0]):
        raise ValueError('Missing commodity column. Check the CSV header.')
    for row in rows:
        r=normalize(row)
        if r.get('commodity','').casefold()!='mango':
            continue
        mango+=1
        try:
            day=parse_day(r.get('arrivaldate') or r.get('date',''))
            if day<=CUTOFF:
                old+=1
                continue
            labels=[r[k] for k in ('state','district','market','commodity','variety')]
            lo,hi,price=[float(r[k]) for k in ('minprice','maxprice','modalprice')]
            if day>now.date() or not all(labels) or not (0<lo<=price<=hi and math.isfinite(hi)):
                raise ValueError
            good.add((day.isoformat(),*labels,r.get('grade',''),lo,hi,price))
        except (KeyError,ValueError):
            bad+=1
    print('Mango rows:',mango,'| Old:',old,'| Invalid:',bad,'| New unique valid rows:',len(good))
    if not good:
        print('No usable newer mango records in this response. Existing data unchanged.')
        return
    dest=Path('data/operational/ogd')/now.strftime('%Y%m%d_%H%M%S_%f')
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/'mango.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(sorted(good))
    (dest/'source.json').write_text(json.dumps(dict(source=source,retrieved=now.isoformat(),cutoff=CUTOFF.isoformat(),invalid=bad),indent=2))
    print('Dates:',min(good)[0],'to',max(good)[0],'| Markets:',len({x[1:4] for x in good}))
    print('Staged for review:',dest)

if __name__=='__main__':
    try:
        main()
    except HTTPError as e:
        sys.exit(f'HTTP {e.code}. Check API access or use a CSV.')
    except (URLError,TimeoutError):
        sys.exit('Connection failed. Try again or use a CSV.')
    except (ValueError,KeyError,OSError,TypeError,AttributeError):
        sys.exit('Unable to process input. Check the file, date format or API response.')
