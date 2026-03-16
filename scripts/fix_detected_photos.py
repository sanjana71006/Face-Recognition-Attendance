import sqlite3, os, re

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

conn = sqlite3.connect(DB_PATH)
cur = conn.cursor()
try:
    cur.execute('SELECT id, photo FROM app_detected ORDER BY time_stamp DESC')
    rows = cur.fetchall()
except Exception as e:
    print('Query failed:', e)
    conn.close()
    raise SystemExit(1)

# list files in detected dir
files = os.listdir(DETECTED_DIR)
files_lower = {f.lower(): f for f in files}

updated = []
unresolved = []

for det_id, photo in rows:
    photo_val = photo or ''
    photo_norm = photo_val.replace('\\', '/').lstrip('/')
    abs_path = os.path.normpath(os.path.join(MEDIA_ROOT, photo_norm))
    if os.path.exists(abs_path):
        # ok
        continue

    # not exists -> try to find candidate
    # extract probable name prefix (part before first underscore) from the DB photo or id
    base = os.path.basename(photo_norm)
    if '_' in base:
        prefix = base.split('_')[0]
    else:
        # fallback to filename without extension
        prefix = os.path.splitext(base)[0]

    prefix_clean = re.sub(r'[^A-Za-z0-9]', '', prefix).lower()
    candidates = []
    for f in files:
        f_clean = re.sub(r'[^A-Za-z0-9_]', '', os.path.splitext(f)[0]).lower()
        if f_clean.startswith(prefix_clean):
            candidates.append(f)

    if len(candidates) == 1:
        newfile = candidates[0]
        new_rel = os.path.join('detected', newfile).replace('\\', '/')
        print(f'Updating id={det_id}: {photo_val} -> {new_rel}')
        try:
            cur.execute('UPDATE app_detected SET photo = ? WHERE id = ?', (new_rel, det_id))
            updated.append((det_id, photo_val, new_rel))
        except Exception as e:
            print('DB update failed for', det_id, e)
            unresolved.append((det_id, photo_val, 'DB update failed'))
    elif len(candidates) > 1:
        print(f'id={det_id} multiple candidates for prefix "{prefix}": {candidates}')
        unresolved.append((det_id, photo_val, 'multiple candidates'))
    else:
        print(f'id={det_id} no candidates found for prefix "{prefix}" (photo was "{photo_val}")')
        unresolved.append((det_id, photo_val, 'no candidates'))

conn.commit()
conn.close()

print('\nDone. Summary:')
print('Updated rows:', len(updated))
if updated:
    for u in updated[:20]:
        print(u)
print('Unresolved:', len(unresolved))
if unresolved:
    for u in unresolved[:20]:
        print(u)
