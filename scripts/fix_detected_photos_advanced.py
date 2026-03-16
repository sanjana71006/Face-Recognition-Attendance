import sqlite3, os, re, math
from datetime import datetime

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MEDIA_ROOT = os.path.join(BASE_DIR, 'media')
DETECTED_DIR = os.path.join(MEDIA_ROOT, 'detected')
DB_PATH = os.path.join(BASE_DIR, 'db.sqlite3')

if not os.path.exists(DB_PATH):
    print('db.sqlite3 not found at', DB_PATH)
    raise SystemExit(1)

if not os.path.isdir(DETECTED_DIR):
    print('Detected dir not found at', DETECTED_DIR)
    raise SystemExit(1)

# helper to parse timestamp from filename like Name_YYYYMMDD_HHMMSS_micro.jpg or Name_YYYY-MM-DD HH:MM:SS... or Name_YYYYMMDDHHMMSS
def parse_ts_from_filename(fname):
    name = os.path.splitext(fname)[0]
    # find longest continuous digit sequence of length >= 8
    digit_seqs = re.findall(r"\d{6,20}", name)
    if not digit_seqs:
        # try to find patterns like YYYY-MM-DD or YYYY_MM_DD
        m = re.search(r"(\d{4})[-_](\d{2})[-_](\d{2})[_T ]?(\d{2})?:?(\d{2})?:?(\d{2})?", name)
        if m:
            parts = m.groups()
            try:
                year = int(parts[0]); month=int(parts[1]); day=int(parts[2])
                hour=int(parts[3] or 0); minute=int(parts[4] or 0); second=int(parts[5] or 0)
                return datetime(year,month,day,hour,minute,second)
            except:
                return None
        return None

    # choose the first long seq and try parse YYYYMMDD_HHMMSS or YYYYMMDDHHMMSS
    seq = digit_seqs[0]
    # if length >= 14 treat as YYYYMMDDHHMMSS... possibly with micros
    if len(seq) >= 14:
        try:
            # take first 14 digits -> YYYYMMDDHHMMSS
            s = seq[:14]
            dt = datetime.strptime(s, '%Y%m%d%H%M%S')
            return dt
        except:
            pass
    # if length == 8 -> YYYYMMDD
    if len(seq) == 8:
        try:
            return datetime.strptime(seq, '%Y%m%d')
        except:
            pass
    # fallback: try to parse common dash/colon timestamp in name
    m = re.search(r"(\d{4})[-_](\d{2})[-_](\d{2})[_ T](\d{2}):(\d{2}):(\d{2})", name)
    if m:
        try:
            return datetime.strptime(m.group(0), '%Y-%m-%d %H:%M:%S')
        except:
            pass
    return None

# read detected files and parse their timestamps
files = os.listdir(DETECTED_DIR)
file_ts = {}
for f in files:
    dt = parse_ts_from_filename(f)
    if dt:
        file_ts[f] = dt

print('Parsed timestamps from', len(file_ts), 'files out of', len(files))

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()
cur.execute('SELECT id, time_stamp, photo FROM app_detected ORDER BY time_stamp DESC')
rows = cur.fetchall()

threshold_seconds = 24 * 3600  # 24 hours
updated = []
not_found = []

for det_id, ts_raw, photo in rows:
    photo_val = photo or ''
    photo_norm = photo_val.replace('\\', '/').lstrip('/')
    abs_path = os.path.normpath(os.path.join(MEDIA_ROOT, photo_norm))
    if os.path.exists(abs_path):
        continue
    # parse DB timestamp
    try:
        db_dt = datetime.fromisoformat(ts_raw)
    except Exception:
        try:
            db_dt = datetime.strptime(str(ts_raw), '%Y-%m-%d %H:%M:%S.%f')
        except Exception:
            # fallback: try parsing without micros
            try:
                db_dt = datetime.strptime(str(ts_raw), '%Y-%m-%d %H:%M:%S')
            except Exception:
                db_dt = None
    if not db_dt:
        not_found.append((det_id, photo_val, 'no db timestamp'))
        continue

    # find candidate file with minimal time diff
    best = None
    best_diff = None
    for f, fdt in file_ts.items():
        diff = abs((fdt - db_dt).total_seconds())
        if best_diff is None or diff < best_diff:
            best_diff = diff
            best = f
    if best and best_diff <= threshold_seconds:
        new_rel = os.path.join('detected', best).replace('\\', '/')
        print(f'Updating id={det_id}: {photo_val} -> {new_rel} (diff={best_diff} s)')
        try:
            cur.execute('UPDATE app_detected SET photo = ? WHERE id = ?', (new_rel, det_id))
            updated.append((det_id, photo_val, new_rel, best_diff))
        except Exception as e:
            not_found.append((det_id, photo_val, f'update failed: {e}'))
    else:
        not_found.append((det_id, photo_val, 'no close match'))

conn.commit()
conn.close()

print('\nAdvanced fix complete')
print('Updated:', len(updated))
print('Unresolved:', len(not_found))
if updated:
    for u in updated[:20]:
        print(u)
if not_found:
    for n in not_found[:20]:
        print(n)
