import sqlite3, os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MEDIA_ROOT = os.path.join(BASE_DIR, 'media')
DB_PATH = os.path.join(BASE_DIR, 'db.sqlite3')

if not os.path.exists(DB_PATH):
    print('db.sqlite3 not found at', DB_PATH)
    raise SystemExit(1)

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()
try:
    cur.execute('SELECT id, time_stamp, photo FROM app_detected ORDER BY time_stamp DESC')
    rows = cur.fetchall()
except Exception as e:
    print('Query failed:', e)
    conn.close()
    raise SystemExit(1)

print(f'Total Detected rows: {len(rows)}')
missing = []
for r in rows[:200]:
    det_id, ts, photo = r
    photo_display = photo if photo is not None else ''
    # Normalize path separators and remove leading slashes
    photo_norm = photo_display.replace('\\', '/').lstrip('/')
    abs_path = os.path.normpath(os.path.join(MEDIA_ROOT, photo_norm))
    exists = os.path.exists(abs_path)
    print(f'id={det_id} time={ts} photo_field="{photo_display}" exists={exists} path={abs_path}')
    if not exists:
        missing.append((det_id, photo_display, abs_path))

print('\nSummary:')
print('Total rows checked:', len(rows[:200]))
print('Missing files:', len(missing))
if missing:
    print('First 10 missing:')
    for m in missing[:10]:
        print(m)

conn.close()
